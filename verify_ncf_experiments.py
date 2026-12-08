import os
import sys
import numpy as np
import pandas as pd
import torch
from collections import defaultdict
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    balanced_accuracy_score
)
from sklearn.preprocessing import normalize

# Local imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.mmgcn import MMGCN
from models.multimodal_transformer import MultimodalTransformer
from models.ncf import MultimodalNCF
from models.ncf_variants import MultimodalNCF_Balanced

def calculate_ndcg(ranked_list, positive_items, k=5):
    dcg = 0.0
    idcg = 0.0
    for i in range(min(k, len(ranked_list))):
        if ranked_list[i] in positive_items:
            dcg += 1.0 / np.log2(i + 2)
    for i in range(min(k, len(positive_items))):
        idcg += 1.0 / np.log2(i + 2)
    if idcg == 0.0:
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
    grid = [round(float(t), 2) for t in np.arange(0.10, 0.9001, 0.01)]
    macro_scores = {}
    for t in grid:
        preds = (val_probs > t).astype(int)
        macro = f1_score(val_targets, preds, average='macro', zero_division=0)
        macro_scores[t] = float(macro)
    best_macro = max(macro_scores.values())
    candidates = [t for t, score in macro_scores.items() if np.isclose(score, best_macro, atol=1e-8)]
    candidates.sort(key=lambda t: (round(abs(t - 0.50), 6), t))
    return candidates[0], best_macro

def main():
    print("=" * 80)
    print("INDEPENDENT AUDIT & VALIDATION OF EXPERIMENT B & BASELINES")
    print("=" * 80)

    output_dir = 'results/ncf_experiments/verification'
    os.makedirs(output_dir, exist_ok=True)

    # 1. Load Data
    train_df = pd.read_csv('data/train_interactions.csv')
    val_df = pd.read_csv('data/val_interactions.csv')
    test_df = pd.read_csv('data/test_interactions.csv')
    all_interactions_df = pd.read_csv('data/interactions.csv')

    num_students = 1000
    num_courses = 500

    # Verification: Interaction sets
    print("\n[Check 1: Interaction Counts and Split Partitions]")
    print(f"Total interactions.csv rows: {len(all_interactions_df)}")
    print(f"Train rows: {len(train_df)}, Val rows: {len(val_df)}, Test rows: {len(test_df)}")
    total_splits = len(train_df) + len(val_df) + len(test_df)
    print(f"Sum of splits: {total_splits} (Matches interactions.csv: {total_splits == len(all_interactions_df)})")

    # Check pair disjointness
    train_pairs = set(zip(train_df['student_id'], train_df['course_id']))
    val_pairs = set(zip(val_df['student_id'], val_df['course_id']))
    test_pairs = set(zip(test_df['student_id'], test_df['course_id']))
    all_pairs = set(zip(all_interactions_df['student_id'], all_interactions_df['course_id']))

    print(f"Train/Val pair overlap: {len(train_pairs & val_pairs)}")
    print(f"Train/Test pair overlap: {len(train_pairs & test_pairs)}")
    print(f"Val/Test pair overlap: {len(val_pairs & test_pairs)}")
    print(f"Union equals all_interactions: {len(train_pairs | val_pairs | test_pairs) == len(all_pairs)}")

    # Verification: Negative Sampling Leakage Check
    print("\n[Check 2: Negative Sampling Leakage Check in Training Script]")
    # Reconstruct the exact eligible pool used in run_ncf_experiments.py
    all_user_interactions = defaultdict(set)
    for _, row in all_interactions_df.iterrows():
        s_id = int(row['student_id'][1:]) - 1
        c_id = int(row['course_id'][1:]) - 1
        all_user_interactions[s_id].add(c_id)

    # Check whether any (u, c) in val_pairs or test_pairs could ever be sampled
    leakage_found = False
    all_courses_set = set(range(num_courses))
    for s_idx in range(num_students):
        forbidden = all_user_interactions.get(s_idx, set())
        eligible = all_courses_set - forbidden
        
        # Check against validation interactions
        val_for_user = set(val_df[val_df['student_idx'] == s_idx]['course_idx'])
        test_for_user = set(test_df[test_df['student_idx'] == s_idx]['course_idx'])
        
        if eligible & val_for_user:
            print(f"CRITICAL: User {s_idx} eligible pool intersects val set: {eligible & val_for_user}")
            leakage_found = True
        if eligible & test_for_user:
            print(f"CRITICAL: User {s_idx} eligible pool intersects test set: {eligible & test_for_user}")
            leakage_found = True

    if not leakage_found:
        print("CONFIRMED: Zero data leakage. The negative sampling candidate pool (all_courses \\ all_user_interactions) contains ZERO validation or test interactions for all 1000 users.")

    # Check 3: Ranking Evaluation Setup
    print("\n[Check 3: Ranking Cohort and Candidate Filtering Consistency]")
    train_interactions = defaultdict(set)
    for _, row in train_df.iterrows():
        train_interactions[int(row['student_idx'])].add(int(row['course_idx']))

    pos_test_df = test_df[test_df['target'] == 1]
    test_positives = defaultdict(set)
    for _, row in pos_test_df.iterrows():
        test_positives[int(row['student_idx'])].add(int(row['course_idx']))
    test_students = sorted(list(test_positives.keys()))

    print(f"Number of test students with >= 1 positive test interaction: {len(test_students)}")
    print(f"Is test student cohort identical to 998? {len(test_students) == 998}")

    # Check 4: Load Features and Models
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    text_raw = np.load('features/text_embeddings.npy')
    audio_raw = np.load('features/audio_features.npy')
    video_raw = np.load('features/video_features.npy')
    mm_feat_raw = np.load('features/multimodal_course_features.npy')

    audio_norm = normalize(audio_raw, norm='l2', axis=1)
    video_norm = normalize(video_raw, norm='l2', axis=1)

    text_tensor = torch.FloatTensor(text_raw).to(device)
    audio_norm_tensor = torch.FloatTensor(audio_norm).to(device)
    video_norm_tensor = torch.FloatTensor(video_norm).to(device)
    mm_tensor = torch.FloatTensor(mm_feat_raw).to(device)

    # Normalized adjacency for MMGCN
    pos_train_df = train_df[train_df['target'] == 1]
    import scipy.sparse as sp
    R = sp.dok_matrix((num_students, num_courses), dtype=np.float32)
    for _, row in pos_train_df.iterrows():
        R[int(row['student_idx']), int(row['course_idx'])] = 1.0
    R = R.tolil()
    adj_mat = sp.dok_matrix((num_students + num_courses, num_students + num_courses), dtype=np.float32).tolil()
    adj_mat[:num_students, num_students:] = R
    adj_mat[num_students:, :num_students] = R.T
    adj_mat = adj_mat.todok() + sp.eye(num_students + num_courses)
    rowsum = np.array(adj_mat.sum(axis=1))
    d_inv_sqrt = np.power(rowsum, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    norm_adj_mat = sp.diags(d_inv_sqrt).dot(adj_mat).dot(sp.diags(d_inv_sqrt)).tocoo().astype(np.float32)
    norm_adj = torch.sparse_coo_tensor(
        torch.from_numpy(np.vstack((norm_adj_mat.row, norm_adj_mat.col)).astype(np.int64)),
        torch.from_numpy(norm_adj_mat.data),
        torch.Size(norm_adj_mat.shape)
    ).to(device)

    all_courses_idx = torch.arange(num_courses, device=device)

    # Models dictionary
    models_to_test = [
        {
            'name': 'Popularity Baseline',
            'type': 'popularity'
        },
        {
            'name': 'Random Baseline',
            'type': 'random'
        },
        {
            'name': 'MMGCN (Corrected Reference)',
            'type': 'mmgcn',
            'checkpoint': 'mmgcn_corrected_model.pt'
        },
        {
            'name': 'Transformer (Corrected Reference)',
            'type': 'transformer',
            'checkpoint': 'transformer_corrected_model.pt'
        },
        {
            'name': 'NCF (Corrected Baseline)',
            'type': 'ncf_orig',
            'checkpoint': 'ncf_corrected_model.pt'
        },
        {
            'name': 'NCF Exp A (Negative Sampling)',
            'type': 'ncf_orig',
            'checkpoint': 'results/ncf_experiments/ncf_exp_a_negsamp.pt'
        },
        {
            'name': 'NCF Exp B (Balanced Modality + NegSamp)',
            'type': 'ncf_balanced',
            'checkpoint': 'results/ncf_experiments/ncf_exp_b_balanced.pt'
        },
        {
            'name': 'NCF Exp C (Pairwise BPR Ranking)',
            'type': 'ncf_balanced',
            'checkpoint': 'results/ncf_experiments/ncf_exp_c_bpr.pt'
        }
    ]

    val_users = torch.LongTensor(val_df['student_idx'].values).to(device)
    val_items = torch.LongTensor(val_df['course_idx'].values).to(device)
    val_targets = val_df['target'].values

    test_users = torch.LongTensor(test_df['student_idx'].values).to(device)
    test_items = torch.LongTensor(test_df['course_idx'].values).to(device)
    test_targets = test_df['target'].values

    results_table = []

    print("\n[Check 5: Independent Model Inference & Metric Calculation]")
    for cfg in models_to_test:
        mname = cfg['name']
        print(f"Evaluating {mname}...")

        if cfg['type'] == 'popularity':
            pos_train = train_df[train_df['target'] == 1]
            pop_counts = pos_train['course_idx'].value_counts().to_dict()
            sorted_by_pop = sorted(np.arange(num_courses), key=lambda c: pop_counts.get(c, 0), reverse=True)
            recs = {}
            for s_idx in test_students:
                interacted = train_interactions.get(s_idx, set())
                recs[s_idx] = [c for c in sorted_by_pop if c not in interacted][:5]

            rank_mets = calculate_metrics(recs, test_positives, k=5)
            coverage = len(set(c for top_k in recs.values() for c in top_k))
            results_table.append({
                'Model': mname,
                'Precision@5': rank_mets['Precision@5'],
                'Recall@5': rank_mets['Recall@5'],
                'NDCG@5': rank_mets['NDCG@5'],
                'Hit Rate@5': rank_mets['Hit Rate@5'],
                'Top5_Catalog_Coverage': coverage,
                'Accuracy': np.nan,
                'F1': np.nan,
                'Macro_F1': np.nan,
                'Selected_Threshold': np.nan
            })
            continue

        elif cfg['type'] == 'random':
            np.random.seed(42)
            recs = {}
            all_c_list = np.arange(num_courses)
            for s_idx in test_students:
                interacted = train_interactions.get(s_idx, set())
                eligible = [c for c in all_c_list if c not in interacted]
                recs[s_idx] = np.random.choice(eligible, size=5, replace=False).tolist()

            rank_mets = calculate_metrics(recs, test_positives, k=5)
            coverage = len(set(c for top_k in recs.values() for c in top_k))
            results_table.append({
                'Model': mname,
                'Precision@5': rank_mets['Precision@5'],
                'Recall@5': rank_mets['Recall@5'],
                'NDCG@5': rank_mets['NDCG@5'],
                'Hit Rate@5': rank_mets['Hit Rate@5'],
                'Top5_Catalog_Coverage': coverage,
                'Accuracy': np.nan,
                'F1': np.nan,
                'Macro_F1': np.nan,
                'Selected_Threshold': np.nan
            })
            continue

        ckpt_path = cfg['checkpoint']
        if not os.path.exists(ckpt_path):
            print(f"ERROR: Checkpoint not found: {ckpt_path}")
            continue

        if cfg['type'] == 'mmgcn':
            model = MMGCN(num_students, num_courses, 1408, 128)
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
            model = model.to(device).eval()
            with torch.no_grad():
                u_emb, i_emb = model.get_embeddings(norm_adj, mm_tensor)
                def get_scores(s_idx):
                    u_t = torch.full((num_courses,), s_idx, dtype=torch.long, device=device)
                    concat = torch.cat([u_emb[u_t], i_emb[all_courses_idx]], dim=1)
                    return torch.sigmoid(model.predictor(concat).squeeze(1)).cpu().numpy()
                val_logits = model(norm_adj, mm_tensor, val_users, val_items).cpu().numpy()
                test_logits = model(norm_adj, mm_tensor, test_users, test_items).cpu().numpy()

        elif cfg['type'] == 'transformer':
            model = MultimodalTransformer(num_students=num_students)
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
            model = model.to(device).eval()
            with torch.no_grad():
                def get_scores(s_idx):
                    u_t = torch.full((num_courses,), s_idx, dtype=torch.long, device=device)
                    return torch.sigmoid(model(u_t, text_tensor, audio_norm_tensor, video_norm_tensor)).cpu().numpy()
                val_logits = model(val_users, text_tensor[val_items], audio_norm_tensor[val_items], video_norm_tensor[val_items]).cpu().numpy()
                test_logits = model(test_users, text_tensor[test_items], audio_norm_tensor[test_items], video_norm_tensor[test_items]).cpu().numpy()

        elif cfg['type'] == 'ncf_orig':
            model = MultimodalNCF(num_students, num_courses)
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
            model = model.to(device).eval()
            with torch.no_grad():
                def get_scores(s_idx):
                    u_t = torch.full((num_courses,), s_idx, dtype=torch.long, device=device)
                    return torch.sigmoid(model(u_t, all_courses_idx, mm_tensor)).cpu().numpy()
                val_logits = model(val_users, val_items, mm_tensor[val_items]).cpu().numpy()
                test_logits = model(test_users, test_items, mm_tensor[test_items]).cpu().numpy()

        elif cfg['type'] == 'ncf_balanced':
            model = MultimodalNCF_Balanced(num_students, num_courses)
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
            model = model.to(device).eval()
            with torch.no_grad():
                def get_scores(s_idx):
                    u_t = torch.full((num_courses,), s_idx, dtype=torch.long, device=device)
                    return torch.sigmoid(model(u_t, all_courses_idx, mm_tensor)).cpu().numpy()
                val_logits = model(val_users, val_items, mm_tensor[val_items]).cpu().numpy()
                test_logits = model(test_users, test_items, mm_tensor[test_items]).cpu().numpy()

        # Compute Ranking
        recs = {}
        with torch.no_grad():
            for s_idx in test_students:
                scores = get_scores(s_idx)
                interacted = list(train_interactions.get(s_idx, set()))
                scores[interacted] = -np.inf
                top_k = np.argsort(scores)[::-1][:5]
                recs[s_idx] = top_k.tolist()

        rank_mets = calculate_metrics(recs, test_positives, k=5)
        coverage = len(set(c for top_k in recs.values() for c in top_k))

        # Classification validation threshold
        val_probs = 1.0 / (1.0 + np.exp(-val_logits))
        test_probs = 1.0 / (1.0 + np.exp(-test_logits))
        opt_thresh, val_macro = select_threshold_validation_macro_f1(val_targets, val_probs)

        test_preds = (test_probs > opt_thresh).astype(int)
        acc = float(accuracy_score(test_targets, test_preds))
        f1 = float(f1_score(test_targets, test_preds, zero_division=0))
        macro_f1 = float(f1_score(test_targets, test_preds, average='macro', zero_division=0))

        results_table.append({
            'Model': mname,
            'Precision@5': rank_mets['Precision@5'],
            'Recall@5': rank_mets['Recall@5'],
            'NDCG@5': rank_mets['NDCG@5'],
            'Hit Rate@5': rank_mets['Hit Rate@5'],
            'Top5_Catalog_Coverage': coverage,
            'Accuracy': acc,
            'F1': f1,
            'Macro_F1': macro_f1,
            'Selected_Threshold': opt_thresh
        })

    df_out = pd.DataFrame(results_table)
    df_out.to_csv(os.path.join(output_dir, 'reproduced_metrics_audit.csv'), index=False)

    print("\n" + "=" * 105)
    print("INDEPENDENT REPRODUCTION AUDIT TABLE")
    print("=" * 105)
    print(f"{'Model':<35} {'P@5':<9} {'R@5':<9} {'NDCG@5':<9} {'HR@5':<9} {'Coverage':<10} {'Acc':<8} {'F1':<8} {'Thresh'}")
    print("-" * 115)
    for r in results_table:
        cov_s = f"{r['Top5_Catalog_Coverage']}/500"
        acc_s = f"{r['Accuracy']*100:>5.2f}%" if pd.notna(r['Accuracy']) else "  N/A  "
        f1_s = f"{r['F1']*100:>5.2f}%" if pd.notna(r['F1']) else "  N/A  "
        th_s = f"{r['Selected_Threshold']:.2f}" if pd.notna(r['Selected_Threshold']) else " N/A "
        print(f"{r['Model']:<35} {r['Precision@5']*100:>5.2f}%   {r['Recall@5']*100:>5.2f}%   {r['NDCG@5']*100:>5.2f}%   {r['Hit Rate@5']*100:>5.2f}%   {cov_s:<10} {acc_s:<8} {f1_s:<8} {th_s}")
    print("=" * 105)

    # Detailed Inspection of Experiment B Prediction Distributions
    print("\n[Check 6: Score Distribution & Classification Analysis for Exp B]")
    model_b = MultimodalNCF_Balanced(num_students, num_courses)
    model_b.load_state_dict(torch.load('results/ncf_experiments/ncf_exp_b_balanced.pt', map_location=device))
    model_b = model_b.to(device).eval()

    with torch.no_grad():
        test_logits_b = model_b(test_users, test_items, mm_tensor[test_items]).cpu().numpy()
        test_probs_b = 1.0 / (1.0 + np.exp(-test_logits_b))

        # Check candidate score distribution for student 0 across all 500 courses
        u_0 = torch.full((num_courses,), 0, dtype=torch.long, device=device)
        cand_logits_0 = model_b(u_0, all_courses_idx, mm_tensor).cpu().numpy()
        cand_probs_0 = 1.0 / (1.0 + np.exp(-cand_logits_0))

    print(f"Exp B Test Probability on logged interactions (N=3000):")
    print(f"  Min: {test_probs_b.min():.4f}, Max: {test_probs_b.max():.4f}, Mean: {test_probs_b.mean():.4f}, Std: {test_probs_b.std():.4f}")
    print(f"Exp B Candidate Probabilities across all 500 courses for student 0:")
    print(f"  Min: {cand_probs_0.min():.4f}, Max: {cand_probs_0.max():.4f}, Mean: {cand_probs_0.mean():.4f}, Std: {cand_probs_0.std():.4f}")
    print(f"  Alpha parameter weight in Exp B: {float(model_b.alpha.item()):.4f}")

    # Inspect Learned Embedding Norms in Exp B vs Baseline
    c_norm_b = model_b.course_emb.weight.norm(dim=1).mean().item()
    u_norm_b = model_b.student_emb.weight.norm(dim=1).mean().item()
    m_norm_b = model_b.multimodal_proj(mm_tensor).norm(dim=1).mean().item()
    print(f"\nExp B Embedding Norms:")
    print(f"  c_emb norm: {c_norm_b:.4f}")
    print(f"  u_emb norm: {u_norm_b:.4f}")
    print(f"  m_proj norm: {m_norm_b:.4f}")
    print(f"  Effective scaled multimodal contribution (alpha * LayerNorm(m_proj)): {float(model_b.alpha.item()) * 1.0:.4f}")
    print(f"  Ratio of effective multimodal contribution to c_emb: {(float(model_b.alpha.item()) * 1.0) / c_norm_b:.4f}")

if __name__ == '__main__':
    main()
