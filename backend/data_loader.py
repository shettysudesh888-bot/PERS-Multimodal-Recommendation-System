from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


class DataValidationError(RuntimeError):
    pass


class DataLoader:
    def __init__(self, base_dir: str | Path | None = None):
        self.base_dir = Path(base_dir or Path(__file__).resolve().parents[1]).resolve()
        self.data_dir = self.base_dir / "data"
        self.features_dir = self.base_dir / "features"
        self.load_data()

    @staticmethod
    def _id_to_index(value: str, prefix: str) -> int:
        value = str(value).strip()
        if not value.startswith(prefix) or not value[len(prefix):].isdigit():
            raise DataValidationError(f"Invalid {prefix}-prefixed identifier: {value!r}")
        return int(value[len(prefix):]) - 1

    def _read_csv(self, name: str) -> pd.DataFrame:
        path = self.data_dir / name
        if not path.is_file():
            raise DataValidationError(f"Required data file is missing: {path}")
        return pd.read_csv(path)

    def _validate_interaction_mapping(self, name: str, frame: pd.DataFrame) -> None:
        required = {"student_id", "course_id", "student_idx", "course_idx", "target"}
        missing = required.difference(frame.columns)
        if missing:
            raise DataValidationError(f"{name} is missing columns: {', '.join(sorted(missing))}")
        expected_students = frame.student_id.map(self.student_id_to_idx)
        expected_courses = frame.course_id.map(self.course_id_to_idx)
        if expected_students.isna().any() or expected_courses.isna().any():
            raise DataValidationError(f"{name} refers to a student or course absent from the catalog.")
        if not (expected_students.astype(int) == frame.student_idx.astype(int)).all():
            raise DataValidationError(f"{name} has student_idx values that do not match student_id.")
        if not (expected_courses.astype(int) == frame.course_idx.astype(int)).all():
            raise DataValidationError(f"{name} has course_idx values that do not match course_id.")

    def load_data(self) -> None:
        self.students_df = self._read_csv("students.csv")
        self.courses_df = self._read_csv("courses.csv")
        self.interactions_df = self._read_csv("interactions.csv")
        self.train_df = self._read_csv("train_interactions.csv")
        self.val_df = self._read_csv("val_interactions.csv")
        self.test_df = self._read_csv("test_interactions.csv")
        for frame, id_column, idx_column, prefix in (
            (self.students_df, "student_id", "student_idx", "S"),
            (self.courses_df, "course_id", "course_idx", "C"),
        ):
            if id_column not in frame or not frame[id_column].is_unique:
                raise DataValidationError(f"{id_column} must exist and be unique.")
            indexes = frame[id_column].map(lambda value: self._id_to_index(value, prefix)).astype(int)
            if idx_column in frame and not (frame[idx_column].astype(int) == indexes).all():
                raise DataValidationError(f"{idx_column} does not match its persisted identifier mapping.")
            frame[idx_column] = indexes

        self.student_id_to_idx = dict(zip(self.students_df.student_id, self.students_df.student_idx))
        self.student_idx_to_id = dict(zip(self.students_df.student_idx, self.students_df.student_id))
        self.course_id_to_idx = dict(zip(self.courses_df.course_id, self.courses_df.course_idx))
        self.course_idx_to_id = dict(zip(self.courses_df.course_idx, self.courses_df.course_id))
        self.num_students = len(self.student_idx_to_id)
        self.num_courses = len(self.course_idx_to_id)
        if set(self.student_idx_to_id) != set(range(self.num_students)) or set(self.course_idx_to_id) != set(range(self.num_courses)):
            raise DataValidationError("Student and course indexes must be contiguous from zero for the saved models.")
        for name, frame in (("train_interactions.csv", self.train_df), ("val_interactions.csv", self.val_df), ("test_interactions.csv", self.test_df)):
            self._validate_interaction_mapping(name, frame)

        self.text_features = np.load(self.features_dir / "text_embeddings.npy")
        self.audio_features = np.load(self.features_dir / "audio_features.npy")
        self.video_features = np.load(self.features_dir / "video_features.npy")
        self.multimodal_features = np.load(self.features_dir / "multimodal_course_features.npy")
        for name, features in (("text_embeddings.npy", self.text_features), ("audio_features.npy", self.audio_features), ("video_features.npy", self.video_features), ("multimodal_course_features.npy", self.multimodal_features)):
            if features.ndim != 2 or features.shape[0] != self.num_courses:
                raise DataValidationError(f"{name} must have one feature row for every course.")

        comparison_path = self.base_dir / "all_models_corrected_comparison.csv"
        if not comparison_path.is_file():
            comparison_path = self.base_dir / "all_models_comparison.csv"
        self.model_comparison_df = pd.read_csv(comparison_path) if comparison_path.is_file() else None
        self.train_interactions_dict = defaultdict(set)
        for row in self.train_df[self.train_df.target == 1].itertuples(index=False):
            self.train_interactions_dict[int(row.student_idx)].add(int(row.course_idx))
        self.all_interacted_dict = defaultdict(set)
        for row in self.interactions_df.itertuples(index=False):
            self.all_interacted_dict[self.student_id_to_idx[row.student_id]].add(self.course_id_to_idx[row.course_id])
        self.student_stats = {}
        for student_id, group in self.interactions_df.groupby("student_id"):
            self.student_stats[self.student_id_to_idx[student_id]] = {
                "total_interactions": int(len(group)),
                "completed_courses": int((group.completed == 1).sum()),
                "liked_courses": int((group.liked == 1).sum()),
                "avg_rating": round(float(group.rating.mean()), 2),
                "avg_watched_percent": round(float(group.watched_percent.mean()), 1),
            }

    def parse_student_index(self, value: str | int) -> int | None:
        if isinstance(value, int):
            return value if value in self.student_idx_to_id else None
        value = str(value).strip()
        if value in self.student_id_to_idx:
            return int(self.student_id_to_idx[value])
        return int(value) if value.isdigit() and int(value) in self.student_idx_to_id else None

    def parse_course_index(self, value: str | int) -> int | None:
        if isinstance(value, int):
            return value if value in self.course_idx_to_id else None
        value = str(value).strip()
        if value in self.course_id_to_idx:
            return int(self.course_id_to_idx[value])
        return int(value) if value.isdigit() and int(value) in self.course_idx_to_id else None

    def get_all_students(self) -> list[dict]:
        return [{"student_id": row.student_id, "student_idx": int(row.student_idx), "education_level": row.education_level, "field": row.field, "primary_interest": row.primary_interest} for row in self.students_df.itertuples(index=False)]

    def get_student_profile(self, value: str | int) -> dict | None:
        student_idx = self.parse_student_index(value)
        if student_idx is None:
            return None
        row = self.students_df.loc[self.students_df.student_idx == student_idx].iloc[0]
        recent_interactions = []
        for interaction in self.interactions_df[self.interactions_df.student_id == row.student_id].head(10).itertuples(index=False):
            course = self.get_course_detail(interaction.course_id)
            recent_interactions.append({"course_id": interaction.course_id, "course_title": course["course_title"] if course else interaction.course_id, "category": course["category"] if course else "", "interaction_type": interaction.interaction_type, "completed": int(interaction.completed), "liked": int(interaction.liked), "rating": float(interaction.rating), "watched_percent": float(interaction.watched_percent)})
        return {"student_id": row.student_id, "student_idx": int(student_idx), "age": int(row.age), "education_level": row.education_level, "field": row.field, "primary_interest": row.primary_interest, "secondary_interest": "" if pd.isna(row.secondary_interest) else row.secondary_interest, "interest_strength": "" if pd.isna(row.interest_strength) else row.interest_strength, "preferred_difficulty": "" if pd.isna(row.preferred_difficulty) else row.preferred_difficulty, "stats": self.student_stats.get(student_idx, {}), "recent_interactions": recent_interactions}

    def _course_media(self, course_id: str) -> dict:
        paths = {"audio": self.base_dir / "audio" / f"{course_id}.mp3", "video": self.base_dir / "videos" / f"{course_id}.mp4", "script": self.base_dir / "scripts" / f"{course_id}.txt"}
        return {kind: path for kind, path in paths.items() if path.is_file()}

    def _course_summary(self, row: pd.Series) -> dict:
        media = self._course_media(row.course_id)
        return {"course_id": row.course_id, "course_idx": int(row.course_idx), "course_title": row.course_title, "category": row.category, "description": row.description, "difficulty": row.difficulty, "topics": "" if pd.isna(row.topics) else row.topics, "has_audio": "audio" in media, "has_video": "video" in media, "has_script": "script" in media}

    def get_all_courses(self, search: str | None = None, category: str | None = None, difficulty: str | None = None) -> list[dict]:
        courses = self.courses_df
        if search:
            courses = courses[courses.course_title.str.contains(search, case=False, na=False) | courses.description.str.contains(search, case=False, na=False)]
        if category and category != "All":
            courses = courses[courses.category.str.casefold() == str(category).casefold()]
        if difficulty and difficulty != "All":
            courses = courses[courses.difficulty.str.casefold() == str(difficulty).casefold()]
        return [self._course_summary(row) for _, row in courses.iterrows()]

    def get_course_detail(self, value: str | int) -> dict | None:
        course_idx = self.parse_course_index(value)
        if course_idx is None:
            return None
        row = self.courses_df.loc[self.courses_df.course_idx == course_idx].iloc[0]
        detail = self._course_summary(row)
        media = self._course_media(row.course_id)
        detail.update({"audio_url": f"/api/media/audio/{row.course_id}.mp3" if "audio" in media else None, "video_url": f"/api/media/video/{row.course_id}.mp4" if "video" in media else None, "script_text": media["script"].read_text(encoding="utf-8") if "script" in media else None})
        return detail

    def get_model_comparison(self) -> list[dict]:
        if self.model_comparison_df is None:
            return []
        rows = []
        for _, row in self.model_comparison_df.iterrows():
            rows.append({
                "model": str(row.Model),
                "accuracy": None if pd.isna(row.Accuracy) else round(float(row.Accuracy) * 100, 2),
                "precision": None if pd.isna(row.Precision) else round(float(row.Precision) * 100, 2),
                "recall": None if pd.isna(row.Recall) else round(float(row.Recall) * 100, 2),
                "f1": None if pd.isna(row.F1) else round(float(row.F1) * 100, 2),
                "precision_at_5": round(float(row["Precision@5"]) * 100, 2),
                "recall_at_5": round(float(row["Recall@5"]) * 100, 2),
                "ndcg_at_5": round(float(row["NDCG@5"]) * 100, 2),
                "hit_rate_at_5": round(float(row["Hit Rate@5"]) * 100, 2)
            })
        return rows
