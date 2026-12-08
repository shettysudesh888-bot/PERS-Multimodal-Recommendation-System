import os
import sys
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
        'Precision@5': np.mean(precisions),
        'Recall@5': np.mean(recalls),
        'NDCG@5': np.mean(ndcgs),
        'Hit Rate@5': np.mean(hits)
    }

def find_optimal_threshold(val_targets, val_probs):
    """Finds decision threshold maximizing Macro-F1 on validation data."""
    best_thresh = 0.5
    best_macro = 0.0
    for t in np.arange(0.1, 0.9, 0.02):
        preds = (val_probs > t).astype(int)
        macro = f1_score(val_targets, preds, average='macro', zero_division=0)
        if macro > best_macro:
            best_macro = macro
            best_thresh = float(t)
    return best_thresh

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("============================================================")
    print("COMPREHENSIVE MODEL EVALUATION (ORIGINAL VS CORRECTED)")
    print(f"Device: {device}")
    print("============================================================\n")

    # Load interaction datasets
    train_df = pd.read_csv('data/train_interactions.csv')
    val_df = pd.read_csv('data/val_interactions.csv')
    test_df = pd.read_csv('data/test_interactions.csv')

    num_students = 1000
    num_courses = 500

    # Load raw and normalized features
    text_raw = np.load('features/text_embeddings.npy')
    audio_raw = np.load('features/audio_features.npy')
    video_raw = np.load('features/video_features.npy')
    mm_feat_raw = np.load('features/multimodal_course_features.npy')

    # L2-normalized features for corrected models
    audio_norm = normalize(audio_raw, norm='l2', axis=1)
    video_norm = normalize(video_raw, norm='l2', axis=1)

    text_tensor = torch.FloatTensor(text_raw).to(device)
    audio_raw_tensor = torch.FloatTensor(audio_raw).to(device)
    video_raw_tensor = torch.FloatTensor(video_raw).to(device)
    audio_norm_tensor = torch.FloatTensor(audio_norm).to(device)
    video_norm_tensor = torch.FloatTensor(video_norm).to(device)
    mm_feat_tensor = torch.FloatTensor(mm_feat_raw).to(device)

    norm_adj = build_normalized_adj(train_df, num_students, num_courses).to(device)

    # Evaluation arrays
    val_users = torch.LongTensor(val_df['student_idx'].values).to(device)
    val_items = torch.LongTensor(val_df['course_idx'].values).to(device)
    val_targets = val_df['target'].values

    test_users = torch.LongTensor(test_df['student_idx'].values).to(device)
    test_items = torch.LongTensor(test_df['course_idx'].values).to(device)
    test_targets = test_df['target'].values

    # Ranking setups
    train_interactions = defaultdict(set)
    for _, row in train_df.iterrows():
        train_interactions[int(row['student_idx'])].add(int(row['course_idx']))

    test_positives = defaultdict(set)
    pos_test_df = test_df[test_df['target'] == 1]
    for _, row in pos_test_df.iterrows():
        test_positives[int(row['student_idx'])].add(int(row['course_idx']))
    test_students = list(test_positives.keys())

    all_courses_idx = torch.arange(num_courses, device=device)

    # Define model configurations to evaluate
    models_to_evaluate = [
        {
            'name': 'MMGCN (Original)',
            'type': 'mmgcn',
            'checkpoint': 'mmgcn_final_model.pt',
            'norm_features': False
        },
        {
            'name': 'MMGCN (Corrected)',
            'type': 'mmgcn',
            'checkpoint': 'mmgcn_corrected_model.pt',
            'norm_features': True
        },
        {
            'name': 'Transformer (Original)',
            'type': 'transformer',
            'checkpoint': 'transformer_final_model.pt',
            'norm_features': False
        },
        {
            'name': 'Transformer (Corrected)',
            'type': 'transformer',
            'checkpoint': 'transformer_corrected_model.pt',
            'norm_features': True
        },
        {
            'name': 'NCF (Original)',
            'type': 'ncf',
            'checkpoint': 'ncf_final_model.pt',
            'norm_features': False
        },
        {
            'name': 'NCF (Corrected)',
            'type': 'ncf',
            'checkpoint': 'ncf_corrected_model.pt',
            'norm_features': True
        }
    ]

    detailed_results = []
    summary_comparison = []

    for cfg in models_to_evaluate:
        ckpt_path = cfg['checkpoint']
        if not os.path.exists(ckpt_path):
            print(f"Skipping {cfg['name']}: {ckpt_path} not found.")
            continue

        print(f"Evaluating {cfg['name']}...")

        # Load appropriate model
        if cfg['type'] == 'mmgcn':
            model = MMGCN(num_students, num_courses, 1408, 128)
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
            model = model.to(device).eval()

            with torch.no_grad():
                val_logits = model(norm_adj, mm_feat_tensor, val_users, val_items).cpu().numpy()
                test_logits = model(norm_adj, mm_feat_tensor, test_users, test_items).cpu().numpy()

                # Ranking function
                u_emb, i_emb = model.get_embeddings(norm_adj, mm_feat_tensor)
                def get_scores(s_idx):
                    u_t = torch.full((num_courses,), s_idx, dtype=torch.long, device=device)
                    concat = torch.cat([u_emb[u_t], i_emb[all_courses_idx]], dim=1)
                    return torch.sigmoid(model.predictor(concat).squeeze(1)).cpu().numpy()

        elif cfg['type'] == 'transformer':
            model = MultimodalTransformer(num_students=num_students)
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
            model = model.to(device).eval()

            a_tensor = audio_norm_tensor if cfg['norm_features'] else audio_raw_tensor
            v_tensor = video_norm_tensor if cfg['norm_features'] else video_raw_tensor

            with torch.no_grad():
                val_logits = model(val_users, text_tensor[val_items], a_tensor[val_items], v_tensor[val_items]).cpu().numpy()
                test_logits = model(test_users, text_tensor[test_items], a_tensor[test_items], v_tensor[test_items]).cpu().numpy()

                def get_scores(s_idx):
                    u_t = torch.full((num_courses,), s_idx, dtype=torch.long, device=device)
                    return torch.sigmoid(model(u_t, text_tensor, a_tensor, v_tensor)).cpu().numpy()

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

        # Standard threshold 0.5
        preds_05 = (test_probs > 0.5).astype(int)
        acc_05 = accuracy_score(test_targets, preds_05)
        prec_05 = precision_score(test_targets, preds_05, zero_division=0)
        rec_05 = recall_score(test_targets, preds_05, zero_division=0)
        f1_05 = f1_score(test_targets, preds_05, zero_division=0)
        macro_f1_05 = f1_score(test_targets, preds_05, average='macro', zero_division=0)
        bal_acc_05 = balanced_accuracy_score(test_targets, preds_05)
        cm_05 = confusion_matrix(test_targets, preds_05)

        # Validation-tuned threshold (tuned on val data ONLY, tested on test data)
        opt_thresh = find_optimal_threshold(val_targets, val_probs)
        preds_opt = (test_probs > opt_thresh).astype(int)
        acc_opt = accuracy_score(test_targets, preds_opt)
        prec_opt = precision_score(test_targets, preds_opt, zero_division=0)
        rec_opt = recall_score(test_targets, preds_opt, zero_division=0)
        f1_opt = f1_score(test_targets, preds_opt, zero_division=0)
        macro_f1_opt = f1_score(test_targets, preds_opt, average='macro', zero_division=0)
        bal_acc_opt = balanced_accuracy_score(test_targets, preds_opt)
        cm_opt = confusion_matrix(test_targets, preds_opt)

        roc_auc = roc_auc_score(test_targets, test_probs)
        pr_auc = average_precision_score(test_targets, test_probs)

        # Ranking evaluation
        recommendations = {}
        with torch.no_grad():
            for s_idx in test_students:
                scores = get_scores(s_idx)
                interacted = list(train_interactions.get(s_idx, set()))
                scores[interacted] = -np.inf
                top_k = np.argsort(scores)[::-1][:5]
                recommendations[s_idx] = top_k.tolist()

        rec_mets = calculate_metrics(recommendations, test_positives, k=5)

        # Append detailed record
        detailed_results.append({
            'Model': cfg['name'],
            'Accuracy': acc_05,
            'Precision': prec_05,
            'Recall': rec_05,
            'F1': f1_05,
            'Macro_F1': macro_f1_05,
            'Balanced_Accuracy': bal_acc_05,
            'ROC_AUC': roc_auc,
            'PR_AUC': pr_auc,
            'TN': int(cm_05[0, 0]),
            'FP': int(cm_05[0, 1]),
            'FN': int(cm_05[1, 0]),
            'TP': int(cm_05[1, 1]),
            'Pct_Positive_Preds': float((preds_05 == 1).mean() * 100),
            'Val_Tuned_Threshold': opt_thresh,
            'Acc_at_Tuned_Thresh': acc_opt,
            'F1_at_Tuned_Thresh': f1_opt,
            'Macro_F1_at_Tuned_Thresh': macro_f1_opt,
            'TN_Tuned': int(cm_opt[0, 0]),
            'FP_Tuned': int(cm_opt[0, 1]),
            'Precision@5': rec_mets['Precision@5'],
            'Recall@5': rec_mets['Recall@5'],
            'NDCG@5': rec_mets['NDCG@5'],
            'Hit Rate@5': rec_mets['Hit Rate@5']
        })

        summary_comparison.append({
            'Model': cfg['name'],
            'Accuracy': acc_05,
            'Precision': prec_05,
            'Recall': rec_05,
            'F1': f1_05,
            'Precision@5': rec_mets['Precision@5'],
            'Recall@5': rec_mets['Recall@5'],
            'NDCG@5': rec_mets['NDCG@5'],
            'Hit Rate@5': rec_mets['Hit Rate@5']
        })

    # ==========================
    # Baselines Evaluation
    # ==========================
    print("Evaluating Popularity Baseline...")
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
        'Accuracy': np.nan,
        'Precision': np.nan,
        'Recall': np.nan,
        'F1': np.nan,
        'Precision@5': pop_mets['Precision@5'],
        'Recall@5': pop_mets['Recall@5'],
        'NDCG@5': pop_mets['NDCG@5'],
        'Hit Rate@5': pop_mets['Hit Rate@5']
    })

    print("Evaluating Random Baseline...")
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
        'Accuracy': np.nan,
        'Precision': np.nan,
        'Recall': np.nan,
        'F1': np.nan,
        'Precision@5': rand_mets['Precision@5'],
        'Recall@5': rand_mets['Recall@5'],
        'NDCG@5': rand_mets['NDCG@5'],
        'Hit Rate@5': rand_mets['Hit Rate@5']
    })

    # Save to CSV files
    df_detailed = pd.DataFrame(detailed_results)
    df_detailed.to_csv('all_models_detailed_metrics.csv', index=False)

    df_summary = pd.DataFrame(summary_comparison)
    df_summary.to_csv('all_models_corrected_comparison.csv', index=False)

    print("\n" + "=" * 80)
    print("SUMMARY COMPARISON TABLE (SAVED TO all_models_corrected_comparison.csv)")
    print("=" * 80)
    print(f"{'Model':<26} {'Acc':<9} {'Prec':<9} {'Rec':<9} {'F1':<9} {'P@5':<9} {'R@5':<9} {'NDCG@5':<9} {'HR@5'}")
    print("-" * 88)
    for r in summary_comparison:
        acc_s = f"{r['Accuracy']*100:>5.2f}%" if pd.notna(r['Accuracy']) else "   N/A  "
        prec_s = f"{r['Precision']*100:>5.2f}%" if pd.notna(r['Precision']) else "   N/A  "
        rec_s = f"{r['Recall']*100:>5.2f}%" if pd.notna(r['Recall']) else "   N/A  "
        f1_s = f"{r['F1']*100:>5.2f}%" if pd.notna(r['F1']) else "   N/A  "
        print(f"{r['Model']:<26} {acc_s} {prec_s} {rec_s} {f1_s} {r['Precision@5']*100:>5.2f}%   {r['Recall@5']*100:>5.2f}%   {r['NDCG@5']*100:>5.2f}%   {r['Hit Rate@5']*100:>5.2f}%")
    print("=" * 80)

if __name__ == '__main__':
    main()
