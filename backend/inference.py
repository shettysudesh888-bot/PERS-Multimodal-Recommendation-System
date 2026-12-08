from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from backend.data_loader import DataLoader
from models.mmgcn import MMGCN
from models.multimodal_transformer import MultimodalTransformer
from models.ncf import MultimodalNCF


class ModelUnavailableError(RuntimeError):
    pass


def build_normalized_adj(frame, num_students: int, num_courses: int) -> torch.Tensor:
    interactions = sp.dok_matrix((num_students, num_courses), dtype=np.float32)
    for row in frame[frame.target == 1].itertuples(index=False):
        interactions[int(row.student_idx), int(row.course_idx)] = 1.0
    adjacency = sp.bmat([[None, interactions], [interactions.T, None]], format="csr", dtype=np.float32)
    adjacency = adjacency + sp.eye(adjacency.shape[0], dtype=np.float32, format="csr")
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    inverse_sqrt = np.zeros_like(degree)
    inverse_sqrt[degree > 0] = np.power(degree[degree > 0], -0.5)
    normalized = sp.diags(inverse_sqrt).dot(adjacency).dot(sp.diags(inverse_sqrt)).tocoo()
    return torch.sparse_coo_tensor(torch.from_numpy(np.vstack((normalized.row, normalized.col)).astype(np.int64)), torch.from_numpy(normalized.data.astype(np.float32)), torch.Size(normalized.shape)).coalesce()


class ModelInference:
    def __init__(self, loader: DataLoader):
        self.loader = loader
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.models, self.model_errors = {}, {}
        self.text_features = torch.as_tensor(loader.text_features, dtype=torch.float32, device=self.device)
        self.audio_features = torch.as_tensor(loader.audio_features, dtype=torch.float32, device=self.device)
        self.video_features = torch.as_tensor(loader.video_features, dtype=torch.float32, device=self.device)
        
        # Consistent L2-normalization for audio and video (used by corrected transformer)
        audio_norm = loader.audio_features / np.maximum(np.linalg.norm(loader.audio_features, axis=1, keepdims=True), 1e-9)
        video_norm = loader.video_features / np.maximum(np.linalg.norm(loader.video_features, axis=1, keepdims=True), 1e-9)
        self.norm_audio_features = torch.as_tensor(audio_norm, dtype=torch.float32, device=self.device)
        self.norm_video_features = torch.as_tensor(video_norm, dtype=torch.float32, device=self.device)
        
        self.multimodal_features = torch.as_tensor(loader.multimodal_features, dtype=torch.float32, device=self.device)
        self.norm_adj = build_normalized_adj(loader.train_df, loader.num_students, loader.num_courses).to(self.device)
        self._load_models()

    def _checkpoint(self, preferred_filename: str, fallback_filename: str) -> tuple[dict, bool]:
        preferred_path = Path(self.loader.base_dir) / preferred_filename
        if preferred_path.is_file():
            return torch.load(preferred_path, map_location=self.device), True
        fallback_path = Path(self.loader.base_dir) / fallback_filename
        if fallback_path.is_file():
            return torch.load(fallback_path, map_location=self.device), False
        raise ModelUnavailableError(f"Checkpoint is missing: {preferred_filename} or {fallback_filename}")

    def _register(self, name: str, model: torch.nn.Module, state: dict) -> None:
        model.load_state_dict(state)
        self.models[name] = model.to(self.device).eval()

    def _load_models(self) -> None:
        self.is_corrected = {}
        for name, method in (("mmgcn", self._load_mmgcn), ("transformer", self._load_transformer), ("ncf", self._load_ncf)):
            try:
                method()
            except Exception as exc:
                self.model_errors[name] = str(exc)

    def _load_mmgcn(self) -> None:
        state, is_corr = self._checkpoint("mmgcn_corrected_model.pt", "mmgcn_final_model.pt")
        students, embedding_dim = state["student_emb.weight"].shape
        _, feature_dim = state["course_proj.0.weight"].shape
        if (students, feature_dim) != (self.loader.num_students, self.multimodal_features.shape[1]):
            raise ModelUnavailableError("MMGCN checkpoint dimensions do not match the loaded dataset/features.")
        self._register("mmgcn", MMGCN(students, self.loader.num_courses, feature_dim, embedding_dim), state)
        self.is_corrected["mmgcn"] = is_corr

    def _load_transformer(self) -> None:
        state, is_corr = self._checkpoint("transformer_corrected_model.pt", "transformer_final_model.pt")
        students, d_model = state["student_emb.weight"].shape
        dimensions = (state["text_proj.weight"].shape[1], state["audio_proj.weight"].shape[1], state["video_proj.weight"].shape[1])
        feature_dimensions = (self.text_features.shape[1], self.audio_features.shape[1], self.video_features.shape[1])
        layers = len({int(key.split(".")[2]) for key in state if key.startswith("transformer.layers.")})
        if students != self.loader.num_students or dimensions != feature_dimensions:
            raise ModelUnavailableError("Transformer checkpoint dimensions do not match the loaded dataset/features.")
        self._register("transformer", MultimodalTransformer(students, *dimensions, d_model=d_model, num_layers=layers), state)
        self.is_corrected["transformer"] = is_corr

    def _load_ncf(self) -> None:
        state, is_corr = self._checkpoint("ncf_corrected_model.pt", "ncf_final_model.pt")
        students, embedding_dim = state["student_emb.weight"].shape
        courses, _ = state["course_emb.weight"].shape
        _, feature_dim = state["multimodal_proj.0.weight"].shape
        if (students, courses, feature_dim) != (self.loader.num_students, self.loader.num_courses, self.multimodal_features.shape[1]):
            raise ModelUnavailableError("NCF checkpoint dimensions do not match the loaded dataset/features.")
        self._register("ncf", MultimodalNCF(students, courses, feature_dim, embedding_dim), state)
        self.is_corrected["ncf"] = is_corr

    def model_status(self) -> dict[str, bool]:
        return {name: name in self.models for name in ("mmgcn", "transformer", "ncf")}

    def get_recommendations(self, student_idx: int, model_name: str, top_k: int, filter_interacted: bool) -> list[dict]:
        if model_name not in self.models:
            raise ModelUnavailableError(self.model_errors.get(model_name, f"{model_name} could not be loaded."))
        with torch.no_grad():
            students = torch.full((self.loader.num_courses,), student_idx, dtype=torch.long, device=self.device)
            courses = torch.arange(self.loader.num_courses, device=self.device)
            if model_name == "mmgcn":
                model = self.models[model_name]
                user_embeddings, course_embeddings = model.get_embeddings(self.norm_adj, self.multimodal_features)
                logits, label = model.predictor(torch.cat((user_embeddings[students], course_embeddings[courses]), dim=1)).squeeze(1), "MMGCN"
            elif model_name == "transformer":
                a_feat = self.norm_audio_features if self.is_corrected.get("transformer", False) else self.audio_features
                v_feat = self.norm_video_features if self.is_corrected.get("transformer", False) else self.video_features
                logits, label = self.models[model_name](students, self.text_features, a_feat, v_feat), "Multimodal Transformer"
            else:
                logits, label = self.models[model_name](students, courses, self.multimodal_features), "Multimodal NCF"
            scores = torch.sigmoid(logits).cpu().numpy().astype(float)
        if filter_interacted:
            scores[list(self.loader.all_interacted_dict.get(student_idx, set()))] = -np.inf
        recommendations = []
        for course_idx in np.argsort(scores)[::-1]:
            if len(recommendations) == top_k:
                break
            score = float(scores[course_idx])
            if not np.isfinite(score):
                continue
            course = self.loader.get_course_detail(int(course_idx))
            recommendations.append({"rank": len(recommendations) + 1, "course_id": course["course_id"], "course_idx": int(course_idx), "course_title": course["course_title"], "category": course["category"], "difficulty": course["difficulty"], "description": course["description"], "score_raw": round(score, 6), "score_percent": round(score * 100, 2), "model_used": label})
        return recommendations
