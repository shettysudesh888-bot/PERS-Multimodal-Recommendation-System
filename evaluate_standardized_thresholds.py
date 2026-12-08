import os
import sys
import json
import numpy as np
import pandas as pd
import torch
import scipy.sparse as sp
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    balanced_accuracy_score
)
from sklearn.preprocessing import normalize
from collections import defaultdict

# Local imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.mmgcn import MMGCN
from models.multimodal_transformer import MultimodalTransformer
from models.ncf import MultimodalNCF

def build_normalized_adj(df, num_students, num_courses):
    pos_df = df[df['target'] == 1]
    R = sp.dok_matrix((num_students, num_courses), dtype=np.float32)
    for _, row in pos_df.iterrows():
        R[int(row['student_idx']), int(row['course_idx'])] = 1.0
    R = R.tolil()

    adj_mat = sp.dok_matrix((num_students + num_courses, num_students + num_courses), dtype=np.float32)
    adj_mat = adj_mat.tolil()
    adj_mat[:num_students, num_students:] = R
    adj_mat[num_students:, :num_students] = R.T
    adj_mat = adj_mat.todok()

    adj_mat = adj_mat + sp.eye(adj_mat.shape[0])
    rowsum = np.array(adj_mat.sum(axis=1))
    d_inv_sqrt = np.power(rowsum, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)

    norm_adj = d_mat_inv_sqrt.dot(adj_mat).dot(d_mat_inv_sqrt)
    coo = norm_adj.tocoo().astype(np.float32)
    indices = torch.from_numpy(np.vstack((coo.row, coo.col)).astype(np.int64))
    values = torch.from_numpy(coo.data)
    shape = torch.Size(coo.shape)

    return torch.sparse_coo_tensor(indices, values, shape)

def calculate_ndcg(ranked_list, positive_items, k=5):
    dcg = 0
    idcg = 0
    for i in range(min(k, len(ranked_list))):
        if ranked_list[i] in positive_items:
            dcg += 1.0 / np.log2(i + 2)
    for i in range(min(k, len(positive_items))):
        idcg += 1.0 / np.log2(i + 2)
    if idcg == 0:
        return 0.0
    return dcg / idcg

def calculate_metrics(recommendations, positive_items_dict, k=5):
    precisions = []
    recalls = []
    ndcgs = []
    hits = []

    for student_idx, top_k in recommendations.items():
        pos_items = positive_items_dict.get(student_idx, set())
        if not pos_items:
            continue

        hits_in_k = len(set(top_k) & pos_items)
        precisions.append(hits_in_k / k)
        recalls.append(hits_in_k / len(pos_items))
        ndcgs.append(calculate_ndcg(top_k, pos_items, k))
        hits.append(1 if hits_in_k > 0 else 0)

    return {
        'Precision@5': float(np.mean(precisions)),
        'Recall@5': float(np.mean(recalls)),
        'NDCG@5': float(np.mean(ndcgs)),
        'Hit Rate@5': float(np.mean(hits))
    }

def select_threshold_validation_macro_f1(val_targets, val_probs):
    """
    Search grid: 0.10 to 0.90 in increments of 0.01 (inclusive).
    Objective: Maximize validation Macro-F1 only.
    Tie-breaking rule:
      1. Choose threshold closest to 0.50 (abs(t - 0.50))
      2. If still tied, choose the lower threshold.
    """
    grid = [round(float(t), 2) for t in np.arange(0.10, 0.9001, 0.01)]
    macro_scores = {}
    
    for t in grid:
        preds = (val_probs > t).astype(int)
        macro = f1_score(val_targets, preds, average='macro', zero_division=0)
        macro_scores[t] = float(macro)
        
    best_macro = max(macro_scores.values())
    
    # Candidate thresholds achieving best macro F1 (within numerical precision)
    candidates = [t for t, score in macro_scores.items() if np.isclose(score, best_macro, atol=1e-8)]
    
    # Sort candidates by:
    # 1. abs(t - 0.50) ascending
    # 2. t ascending (lower threshold)
    candidates.sort(key=lambda t: (round(abs(t - 0.50), 6), t))
    selected_threshold = candidates[0]
    
    return selected_threshold, best_macro, macro_scores

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=" * 70)
    print("STANDARDIZED CLASSIFICATION THRESHOLD EVALUATION (VALIDATION-ONLY)")
    print(f"Device: {device}")
    print("=" * 70)

    # 1. Output directory
    output_dir = 'results/threshold_standardized'
    os.makedirs(output_dir, exist_ok=True)

    # 2. Load interaction datasets
    train_df = pd.read_csv('data/train_interactions.csv')
    val_df = pd.read_csv('data/val_interactions.csv')
    test_df = pd.read_csv('data/test_interactions.csv')

    num_students = 1000
    num_courses = 500

    # 3. Load feature arrays
    text_raw = np.load('features/text_embeddings.npy')
    audio_raw = np.load('features/audio_features.npy')
    video_raw = np.load('features/video_features.npy')
    mm_feat_raw = np.load('features/multimodal_course_features.npy')

    # L2-normalized features matching corrected models
    audio_norm = normalize(audio_raw, norm='l2', axis=1)
    video_norm = normalize(video_raw, norm='l2', axis=1)

    text_tensor = torch.FloatTensor(text_raw).to(device)
    audio_norm_tensor = torch.FloatTensor(audio_norm).to(device)
    video_norm_tensor = torch.FloatTensor(video_norm).to(device)
    mm_feat_tensor = torch.FloatTensor(mm_feat_raw).to(device)

    norm_adj = build_normalized_adj(train_df, num_students, num_courses).to(device)

    # Validation and Test Tensors
    val_users = torch.LongTensor(val_df['student_idx'].values).to(device)
    val_items = torch.LongTensor(val_df['course_idx'].values).to(device)
    val_targets = val_df['target'].values

    test_users = torch.LongTensor(test_df['student_idx'].values).to(device)
    test_items = torch.LongTensor(test_df['course_idx'].values).to(device)
    test_targets = test_df['target'].values

    # Ranking setups: identical to evaluate_corrected_models.py
    train_interactions = defaultdict(set)
    for _, row in train_df.iterrows():
        train_interactions[int(row['student_idx'])].add(int(row['course_idx']))

    test_positives = defaultdict(set)
    pos_test_df = test_df[test_df['target'] == 1]
    for _, row in pos_test_df.iterrows():
        test_positives[int(row['student_idx'])].add(int(row['course_idx']))
    test_students = list(test_positives.keys())

    all_courses_idx = torch.arange(num_courses, device=device)

    # Corrected models to evaluate
    models_to_evaluate = [
        {
            'name': 'MMGCN (Corrected)',
            'short_name': 'MMGCN',
            'type': 'mmgcn',
            'checkpoint': 'mmgcn_corrected_model.pt'
        },
        {
            'name': 'Transformer (Corrected)',
            'short_name': 'Multimodal Transformer',
            'type': 'transformer',
            'checkpoint': 'transformer_corrected_model.pt'
        },
        {
            'name': 'NCF (Corrected)',
            'short_name': 'Multimodal NCF',
            'type': 'ncf',
            'checkpoint': 'ncf_corrected_model.pt'
        }
    ]

    all_grid_scores = {}
    detailed_metrics = []
    summary_comparison = []

    for cfg in models_to_evaluate:
        ckpt_path = cfg['checkpoint']
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Required checkpoint missing: {ckpt_path}")

        print(f"\n--- Processing {cfg['name']} ---")

        # Load model architecture and checkpoint
        if cfg['type'] == 'mmgcn':
            model = MMGCN(num_students, num_courses, 1408, 128)
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
            model = model.to(device).eval()

            with torch.no_grad():
                val_logits = model(norm_adj, mm_feat_tensor, val_users, val_items).cpu().numpy()
                test_logits = model(norm_adj, mm_feat_tensor, test_users, test_items).cpu().numpy()

                u_emb, i_emb = model.get_embeddings(norm_adj, mm_feat_tensor)
                def get_scores(s_idx):
                    u_t = torch.full((num_courses,), s_idx, dtype=torch.long, device=device)
                    concat = torch.cat([u_emb[u_t], i_emb[all_courses_idx]], dim=1)
                    return torch.sigmoid(model.predictor(concat).squeeze(1)).cpu().numpy()

        elif cfg['type'] == 'transformer':
            model = MultimodalTransformer(num_students=num_students)
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
            model = model.to(device).eval()

            with torch.no_grad():
                val_logits = model(val_users, text_tensor[val_items], audio_norm_tensor[val_items], video_norm_tensor[val_items]).cpu().numpy()
                test_logits = model(test_users, text_tensor[test_items], audio_norm_tensor[test_items], video_norm_tensor[test_items]).cpu().numpy()

                def get_scores(s_idx):
                    u_t = torch.full((num_courses,), s_idx, dtype=torch.long, device=device)
                    return torch.sigmoid(model(u_t, text_tensor, audio_norm_tensor, video_norm_tensor)).cpu().numpy()

        elif cfg['type'] == 'ncf':
            model = MultimodalNCF(num_students, num_courses)
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
            model = model.to(device).eval()

            with torch.no_grad():
                val_logits = model(val_users, val_items, mm_feat_tensor[val_items]).cpu().numpy()
                test_logits = model(test_users, test_items, mm_feat_tensor[test_items]).cpu().numpy()

                def get_scores(s_idx):
                    u_t = torch.full((num_courses,), s_idx, dtype=torch.long, device=device)
                    return torch.sigmoid(model(u_t, all_courses_idx, mm_feat_tensor)).cpu().numpy()

        # Probabilities
        val_probs = 1.0 / (1.0 + np.exp(-val_logits))
        test_probs = 1.0 / (1.0 + np.exp(-test_logits))

        # Validation Macro-F1 threshold selection (grid: 0.10 to 0.90, step 0.01)
        selected_thresh, val_macro_f1, grid_scores = select_threshold_validation_macro_f1(val_targets, val_probs)
        all_grid_scores[cfg['name']] = grid_scores

        print(f"Selected Validation Threshold: {selected_thresh:.2f}")
        print(f"Validation Macro-F1 at Selected Threshold: {val_macro_f1:.4f}")

        # Single-pass Test Evaluation at frozen selected threshold
        test_preds = (test_probs > selected_thresh).astype(int)

        test_acc = float(accuracy_score(test_targets, test_preds))
        test_prec = float(precision_score(test_targets, test_preds, zero_division=0))
        test_rec = float(recall_score(test_targets, test_preds, zero_division=0))
        test_f1 = float(f1_score(test_targets, test_preds, zero_division=0))
        test_macro_f1 = float(f1_score(test_targets, test_preds, average='macro', zero_division=0))
        test_bal_acc = float(balanced_accuracy_score(test_targets, test_preds))
        test_roc_auc = float(roc_auc_score(test_targets, test_probs))
        test_pr_auc = float(average_precision_score(test_targets, test_probs))

        cm = confusion_matrix(test_targets, test_preds)
        tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
        specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

        # Continuous Ranking Evaluation (Unchanged)
        recommendations = {}
        with torch.no_grad():
            for s_idx in test_students:
                scores = get_scores(s_idx)
                interacted = list(train_interactions.get(s_idx, set()))
                scores[interacted] = -np.inf
                top_k = np.argsort(scores)[::-1][:5]
                recommendations[s_idx] = top_k.tolist()

        rec_mets = calculate_metrics(recommendations, test_positives, k=5)

        detailed_metrics.append({
            'Model': cfg['name'],
            'Checkpoint': cfg['checkpoint'],
            'Selected_Val_Threshold': selected_thresh,
            'Val_Macro_F1': val_macro_f1,
            'Test_Accuracy': test_acc,
            'Test_Precision': test_prec,
            'Test_Recall': test_rec,
            'Test_Specificity': specificity,
            'Test_F1': test_f1,
            'Test_Macro_F1': test_macro_f1,
            'Test_Balanced_Accuracy': test_bal_acc,
            'Test_ROC_AUC': test_roc_auc,
            'Test_PR_AUC': test_pr_auc,
            'TN': tn,
            'FP': fp,
            'FN': fn,
            'TP': tp,
            'Precision@5': rec_mets['Precision@5'],
            'Recall@5': rec_mets['Recall@5'],
            'NDCG@5': rec_mets['NDCG@5'],
            'Hit Rate@5': rec_mets['Hit Rate@5']
        })

        summary_comparison.append({
            'Model': cfg['name'],
            'Selected_Threshold': selected_thresh,
            'Accuracy': test_acc,
            'Precision': test_prec,
            'Recall': test_rec,
            'Specificity': specificity,
            'F1': test_f1,
            'Macro_F1': test_macro_f1,
            'Precision@5': rec_mets['Precision@5'],
            'Recall@5': rec_mets['Recall@5'],
            'NDCG@5': rec_mets['NDCG@5'],
            'Hit Rate@5': rec_mets['Hit Rate@5']
        })

    # ==========================
    # Baselines Evaluation
    # ==========================
    print("\n--- Evaluating Popularity Baseline ---")
    pos_train = train_df[train_df['target'] == 1]
    pop_counts = pos_train['course_idx'].value_counts().to_dict()
    sorted_by_pop = sorted(np.arange(num_courses), key=lambda c: pop_counts.get(c, 0), reverse=True)

    pop_recs = {}
    for s_idx in test_students:
        interacted = train_interactions.get(s_idx, set())
        cand = [c for c in sorted_by_pop if c not in interacted][:5]
        pop_recs[s_idx] = cand
    pop_mets = calculate_metrics(pop_recs, test_positives, k=5)

    summary_comparison.append({
        'Model': 'Popularity Baseline',
        'Selected_Threshold': np.nan,
        'Accuracy': np.nan,
        'Precision': np.nan,
        'Recall': np.nan,
        'Specificity': np.nan,
        'F1': np.nan,
        'Macro_F1': np.nan,
        'Precision@5': pop_mets['Precision@5'],
        'Recall@5': pop_mets['Recall@5'],
        'NDCG@5': pop_mets['NDCG@5'],
        'Hit Rate@5': pop_mets['Hit Rate@5']
    })

    print("--- Evaluating Random Baseline ---")
    np.random.seed(42)
    rand_recs = {}
    all_courses_list = np.arange(num_courses)
    for s_idx in test_students:
        interacted = train_interactions.get(s_idx, set())
        eligible = [c for c in all_courses_list if c not in interacted]
        rand_recs[s_idx] = np.random.choice(eligible, size=5, replace=False).tolist()
    rand_mets = calculate_metrics(rand_recs, test_positives, k=5)

    summary_comparison.append({
        'Model': 'Random Baseline',
        'Selected_Threshold': np.nan,
        'Accuracy': np.nan,
        'Precision': np.nan,
        'Recall': np.nan,
        'Specificity': np.nan,
        'F1': np.nan,
        'Macro_F1': np.nan,
        'Precision@5': rand_mets['Precision@5'],
        'Recall@5': rand_mets['Recall@5'],
        'NDCG@5': rand_mets['NDCG@5'],
        'Hit Rate@5': rand_mets['Hit Rate@5']
    })

    # Save to files
    df_detailed = pd.DataFrame(detailed_metrics)
    df_detailed.to_csv(os.path.join(output_dir, 'standardized_detailed_metrics.csv'), index=False)

    df_summary = pd.DataFrame(summary_comparison)
    df_summary.to_csv(os.path.join(output_dir, 'standardized_model_comparison.csv'), index=False)

    df_grid = pd.DataFrame(all_grid_scores)
    df_grid.index.name = 'Threshold'
    df_grid.to_csv(os.path.join(output_dir, 'validation_grid_search_macro_f1.csv'))

    print("\n" + "=" * 95)
    print("SUMMARY COMPARISON TABLE AT STANDARDIZED THRESHOLDS")
    print("=" * 95)
    print(f"{'Model':<25} {'Thresh':<7} {'Acc':<8} {'Prec':<8} {'Rec':<8} {'Spec':<8} {'F1':<8} {'P@5':<8} {'R@5':<8} {'NDCG@5':<8} {'HR@5'}")
    print("-" * 105)
    for r in summary_comparison:
        th_s = f"{r['Selected_Threshold']:.2f}" if pd.notna(r['Selected_Threshold']) else " N/A "
        acc_s = f"{r['Accuracy']*100:>5.2f}%" if pd.notna(r['Accuracy']) else "  N/A  "
        prec_s = f"{r['Precision']*100:>5.2f}%" if pd.notna(r['Precision']) else "  N/A  "
        rec_s = f"{r['Recall']*100:>5.2f}%" if pd.notna(r['Recall']) else "  N/A  "
        spec_s = f"{r['Specificity']*100:>5.2f}%" if pd.notna(r['Specificity']) else "  N/A  "
        f1_s = f"{r['F1']*100:>5.2f}%" if pd.notna(r['F1']) else "  N/A  "
        print(f"{r['Model']:<25} {th_s:<7} {acc_s:<8} {prec_s:<8} {rec_s:<8} {spec_s:<8} {f1_s:<8} {r['Precision@5']*100:>5.2f}%  {r['Recall@5']*100:>5.2f}%  {r['NDCG@5']*100:>5.2f}%  {r['Hit Rate@5']*100:>5.2f}%")
    print("=" * 95)

if __name__ == '__main__':
    main()
