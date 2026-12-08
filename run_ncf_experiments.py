import os
import sys
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    balanced_accuracy_score
)
from collections import defaultdict

# Local imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.ncf import MultimodalNCF
from models.ncf_variants import MultimodalNCF_Balanced

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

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

class NegativeSamplingDataset(Dataset):
    """
    Constructs pointwise dataset with K sampled negatives per positive interaction.
    Negatives are sampled strictly from unobserved candidate items: {0..499} \ all_user_interactions.
    This guarantees zero leakage into validation or test interactions.
    """
    def __init__(self, pos_pairs, all_user_interactions, num_courses=500, num_negatives=4, seed=42):
        self.pos_pairs = pos_pairs
        self.all_user_interactions = all_user_interactions
        self.num_courses = num_courses
        self.num_negatives = num_negatives
        self.rng = np.random.RandomState(seed)
        self._sample_data()

    def _sample_data(self):
        users = []
        items = []
        labels = []
        all_courses_set = set(range(self.num_courses))

        for u, i in self.pos_pairs:
            # Positive instance
            users.append(u)
            items.append(i)
            labels.append(1.0)

            # Sample K negative instances
            forbidden = self.all_user_interactions.get(u, set())
            eligible = list(all_courses_set - forbidden)
            if len(eligible) >= self.num_negatives:
                neg_choices = self.rng.choice(eligible, size=self.num_negatives, replace=False)
            else:
                neg_choices = self.rng.choice(eligible, size=self.num_negatives, replace=True)

            for neg_item in neg_choices:
                users.append(u)
                items.append(neg_item)
                labels.append(0.0)

        self.users = np.array(users, dtype=np.int64)
        self.items = np.array(items, dtype=np.int64)
        self.labels = np.array(labels, dtype=np.float32)

    def resample(self, epoch_seed):
        self.rng = np.random.RandomState(epoch_seed)
        self._sample_data()

    def __len__(self):
        return len(self.users)

    def __getitem__(self, idx):
        return self.users[idx], self.items[idx], self.labels[idx]

class BPRDataset(Dataset):
    """
    Constructs (user, pos_item, neg_item) triplets for pairwise ranking loss.
    """
    def __init__(self, pos_pairs, all_user_interactions, num_courses=500, seed=42):
        self.pos_pairs = pos_pairs
        self.all_user_interactions = all_user_interactions
        self.num_courses = num_courses
        self.rng = np.random.RandomState(seed)
        self.all_courses_set = set(range(self.num_courses))

    def __len__(self):
        return len(self.pos_pairs)

    def __getitem__(self, idx):
        u, pos_i = self.pos_pairs[idx]
        forbidden = self.all_user_interactions.get(u, set())
        eligible = list(self.all_courses_set - forbidden)
        neg_i = self.rng.choice(eligible)
        return u, pos_i, neg_i

def evaluate_ranking(model, test_students, train_interactions, test_positives, mm_tensor, num_courses, device):
    model.eval()
    all_courses_idx = torch.arange(num_courses, device=device)
    recommendations = {}
    with torch.no_grad():
        for s_idx in test_students:
            u_t = torch.full((num_courses,), s_idx, dtype=torch.long, device=device)
            scores = torch.sigmoid(model(u_t, all_courses_idx, mm_tensor)).cpu().numpy()
            interacted = list(train_interactions.get(s_idx, set()))
            scores[interacted] = -np.inf
            top_k = np.argsort(scores)[::-1][:5]
            recommendations[s_idx] = top_k.tolist()
    return calculate_metrics(recommendations, test_positives, k=5)

def evaluate_classification(model, val_users, val_items, val_targets, test_users, test_items, test_targets, mm_tensor):
    model.eval()
    with torch.no_grad():
        val_logits = model(val_users, val_items, mm_tensor[val_items]).cpu().numpy()
        test_logits = model(test_users, test_items, mm_tensor[test_items]).cpu().numpy()

    val_probs = 1.0 / (1.0 + np.exp(-val_logits))
    test_probs = 1.0 / (1.0 + np.exp(-test_logits))

    opt_thresh, val_macro_f1 = select_threshold_validation_macro_f1(val_targets, val_probs)

    test_preds = (test_probs > opt_thresh).astype(int)
    acc = float(accuracy_score(test_targets, test_preds))
    prec = float(precision_score(test_targets, test_preds, zero_division=0))
    rec = float(recall_score(test_targets, test_preds, zero_division=0))
    f1 = float(f1_score(test_targets, test_preds, zero_division=0))
    macro_f1 = float(f1_score(test_targets, test_preds, average='macro', zero_division=0))
    bal_acc = float(balanced_accuracy_score(test_targets, test_preds))
    roc_auc = float(roc_auc_score(test_targets, test_probs))
    pr_auc = float(average_precision_score(test_targets, test_probs))
    cm = confusion_matrix(test_targets, test_preds)
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    return {
        'Selected_Threshold': opt_thresh,
        'Val_Macro_F1': val_macro_f1,
        'Accuracy': acc,
        'Precision': prec,
        'Recall': rec,
        'Specificity': spec,
        'F1': f1,
        'Macro_F1': macro_f1,
        'Balanced_Accuracy': bal_acc,
        'ROC_AUC': roc_auc,
        'PR_AUC': pr_auc,
        'TN': tn,
        'FP': fp,
        'FN': fn,
        'TP': tp
    }

def main():
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=" * 75)
    print("CONTROLLED NCF EXPERIMENTS (RANKING OPTIMIZATION)")
    print(f"Device: {device}")
    print("=" * 75)

    output_dir = 'results/ncf_experiments'
    os.makedirs(output_dir, exist_ok=True)

    # 1. Load Data
    train_df = pd.read_csv('data/train_interactions.csv')
    val_df = pd.read_csv('data/val_interactions.csv')
    test_df = pd.read_csv('data/test_interactions.csv')
    all_df = pd.read_csv('data/interactions.csv')

    num_students = 1000
    num_courses = 500

    mm_feat_raw = np.load('features/multimodal_course_features.npy')
    mm_tensor = torch.FloatTensor(mm_feat_raw).to(device)

    # All student interactions across entire dataset to strictly prevent negative leakage
    all_user_interactions = defaultdict(set)
    for _, row in all_df.iterrows():
        s_id = int(row['student_id'][1:]) - 1
        c_id = int(row['course_id'][1:]) - 1
        all_user_interactions[s_id].add(c_id)

    # Training positive pairs
    train_pos_df = train_df[train_df['target'] == 1]
    pos_pairs = list(zip(train_pos_df['student_idx'].astype(int), train_pos_df['course_idx'].astype(int)))

    # Training interactions to filter during ranking
    train_interactions = defaultdict(set)
    for _, row in train_df.iterrows():
        train_interactions[int(row['student_idx'])].add(int(row['course_idx']))

    # Validation and test interaction sets for ranking
    val_pos_df = val_df[val_df['target'] == 1]
    val_positives = defaultdict(set)
    for _, row in val_pos_df.iterrows():
        val_positives[int(row['student_idx'])].add(int(row['course_idx']))
    val_students = list(val_positives.keys())

    test_pos_df = test_df[test_df['target'] == 1]
    test_positives = defaultdict(set)
    for _, row in test_pos_df.iterrows():
        test_positives[int(row['student_idx'])].add(int(row['course_idx']))
    test_students = list(test_positives.keys())

    # Evaluation tensors
    val_users = torch.LongTensor(val_df['student_idx'].values).to(device)
    val_items = torch.LongTensor(val_df['course_idx'].values).to(device)
    val_targets = val_df['target'].values

    test_users = torch.LongTensor(test_df['student_idx'].values).to(device)
    test_items = torch.LongTensor(test_df['course_idx'].values).to(device)
    test_targets = test_df['target'].values

    all_results = []

    # =========================================================================
    # REPRODUCE BASELINE: NCF (Corrected)
    # =========================================================================
    print("\n--- Verifying Baseline: NCF (Corrected) ---")
    base_model = MultimodalNCF(num_students, num_courses).to(device)
    base_model.load_state_dict(torch.load('ncf_corrected_model.pt', map_location=device))
    base_model.eval()

    base_rank = evaluate_ranking(base_model, test_students, train_interactions, test_positives, mm_tensor, num_courses, device)
    base_cls = evaluate_classification(base_model, val_users, val_items, val_targets, test_users, test_items, test_targets, mm_tensor)

    all_results.append({
        'Experiment': 'NCF (Corrected Baseline)',
        'Checkpoint': 'ncf_corrected_model.pt',
        'Objective': 'Pointwise BCE (Observed Only)',
        'Neg_Ratio': 0,
        **base_cls,
        **base_rank
    })

    # =========================================================================
    # EXPERIMENT A: Negative Sampling (K=4) with Standard NCF
    # =========================================================================
    print("\n--- Running Experiment A: Negative Sampling (K=4) ---")
    set_seed(42)
    exp_a_dataset = NegativeSamplingDataset(pos_pairs, all_user_interactions, num_courses=num_courses, num_negatives=4, seed=42)
    exp_a_loader = DataLoader(exp_a_dataset, batch_size=512, shuffle=True)

    model_a = MultimodalNCF(num_students, num_courses).to(device)
    optimizer_a = torch.optim.Adam(model_a.parameters(), lr=1e-3, weight_decay=1e-5)
    criterion_a = nn.BCEWithLogitsLoss()

    best_val_ndcg_a = 0.0
    best_epoch_a = 0
    patience_a = 6
    patience_cnt_a = 0
    history_a = []

    for epoch in range(1, 25):
        model_a.train()
        exp_a_dataset.resample(42 + epoch)
        train_loss = 0.0
        for u, i, targets in exp_a_loader:
            u, i, targets = u.to(device), i.to(device), targets.to(device)
            optimizer_a.zero_grad()
            logits = model_a(u, i, mm_tensor[i])
            loss = criterion_a(logits, targets)
            loss.backward()
            optimizer_a.step()
            train_loss += loss.item() * len(targets)
        train_loss /= len(exp_a_loader.dataset)

        # Validation ranking NDCG@5 as model selection metric
        val_mets = evaluate_ranking(model_a, val_students, train_interactions, val_positives, mm_tensor, num_courses, device)
        val_ndcg = val_mets['NDCG@5']

        history_a.append({'epoch': epoch, 'train_loss': train_loss, 'val_ndcg': val_ndcg, 'val_hr': val_mets['Hit Rate@5']})
        print(f"Epoch {epoch:02d} | Train Loss: {train_loss:.4f} | Val NDCG@5: {val_ndcg*100:.2f}% | Val HR@5: {val_mets['Hit Rate@5']*100:.2f}%")

        if val_ndcg > best_val_ndcg_a:
            best_val_ndcg_a = val_ndcg
            best_epoch_a = epoch
            patience_cnt_a = 0
            torch.save(model_a.state_dict(), os.path.join(output_dir, 'ncf_exp_a_negsamp.pt'))
        else:
            patience_cnt_a += 1
            if patience_cnt_a >= patience_a:
                print(f"Early stopping at epoch {epoch}. Best epoch was {best_epoch_a} (Val NDCG: {best_val_ndcg_a*100:.2f}%)")
                break

    # Evaluate best Exp A model
    model_a.load_state_dict(torch.load(os.path.join(output_dir, 'ncf_exp_a_negsamp.pt'), map_location=device))
    rank_a = evaluate_ranking(model_a, test_students, train_interactions, test_positives, mm_tensor, num_courses, device)
    cls_a = evaluate_classification(model_a, val_users, val_items, val_targets, test_users, test_items, test_targets, mm_tensor)
    pd.DataFrame(history_a).to_csv(os.path.join(output_dir, 'ncf_exp_a_history.csv'), index=False)

    all_results.append({
        'Experiment': 'Exp A: Negative Sampling (K=4)',
        'Checkpoint': 'results/ncf_experiments/ncf_exp_a_negsamp.pt',
        'Objective': 'Pointwise BCE with Neg Sampling',
        'Neg_Ratio': 4,
        **cls_a,
        **rank_a
    })

    # =========================================================================
    # EXPERIMENT B: Multimodal & Collaborative Balance (Learnable Alpha + NegSamp)
    # =========================================================================
    print("\n--- Running Experiment B: Multimodal & Collaborative Balance ---")
    set_seed(42)
    exp_b_dataset = NegativeSamplingDataset(pos_pairs, all_user_interactions, num_courses=num_courses, num_negatives=4, seed=42)
    exp_b_loader = DataLoader(exp_b_dataset, batch_size=512, shuffle=True)

    model_b = MultimodalNCF_Balanced(num_students, num_courses, init_alpha=0.2).to(device)
    optimizer_b = torch.optim.Adam(model_b.parameters(), lr=1e-3, weight_decay=1e-5)
    criterion_b = nn.BCEWithLogitsLoss()

    best_val_ndcg_b = 0.0
    best_epoch_b = 0
    patience_b = 6
    patience_cnt_b = 0
    history_b = []

    for epoch in range(1, 25):
        model_b.train()
        exp_b_dataset.resample(42 + epoch)
        train_loss = 0.0
        for u, i, targets in exp_b_loader:
            u, i, targets = u.to(device), i.to(device), targets.to(device)
            optimizer_b.zero_grad()
            logits = model_b(u, i, mm_tensor[i])
            loss = criterion_b(logits, targets)
            loss.backward()
            optimizer_b.step()
            train_loss += loss.item() * len(targets)
        train_loss /= len(exp_b_loader.dataset)

        val_mets = evaluate_ranking(model_b, val_students, train_interactions, val_positives, mm_tensor, num_courses, device)
        val_ndcg = val_mets['NDCG@5']
        alpha_val = float(model_b.alpha.item())

        history_b.append({'epoch': epoch, 'train_loss': train_loss, 'val_ndcg': val_ndcg, 'val_hr': val_mets['Hit Rate@5'], 'alpha': alpha_val})
        print(f"Epoch {epoch:02d} | Train Loss: {train_loss:.4f} | Alpha: {alpha_val:.4f} | Val NDCG@5: {val_ndcg*100:.2f}% | Val HR@5: {val_mets['Hit Rate@5']*100:.2f}%")

        if val_ndcg > best_val_ndcg_b:
            best_val_ndcg_b = val_ndcg
            best_epoch_b = epoch
            patience_cnt_b = 0
            torch.save(model_b.state_dict(), os.path.join(output_dir, 'ncf_exp_b_balanced.pt'))
        else:
            patience_cnt_b += 1
            if patience_cnt_b >= patience_b:
                print(f"Early stopping at epoch {epoch}. Best epoch was {best_epoch_b} (Val NDCG: {best_val_ndcg_b*100:.2f}%)")
                break

    model_b.load_state_dict(torch.load(os.path.join(output_dir, 'ncf_exp_b_balanced.pt'), map_location=device))
    rank_b = evaluate_ranking(model_b, test_students, train_interactions, test_positives, mm_tensor, num_courses, device)
    cls_b = evaluate_classification(model_b, val_users, val_items, val_targets, test_users, test_items, test_targets, mm_tensor)
    pd.DataFrame(history_b).to_csv(os.path.join(output_dir, 'ncf_exp_b_history.csv'), index=False)

    all_results.append({
        'Experiment': 'Exp B: Balanced Modality (Alpha+LN+NegSamp)',
        'Checkpoint': 'results/ncf_experiments/ncf_exp_b_balanced.pt',
        'Objective': 'Pointwise BCE with Balanced Modality',
        'Neg_Ratio': 4,
        **cls_b,
        **rank_b
    })

    # =========================================================================
    # EXPERIMENT C: Pairwise Ranking (BPR Loss)
    # =========================================================================
    print("\n--- Running Experiment C: Pairwise Ranking (BPR Loss) ---")
    set_seed(42)
    bpr_dataset = BPRDataset(pos_pairs, all_user_interactions, num_courses=num_courses, seed=42)
    bpr_loader = DataLoader(bpr_dataset, batch_size=512, shuffle=True)

    model_c = MultimodalNCF_Balanced(num_students, num_courses, init_alpha=0.2).to(device)
    optimizer_c = torch.optim.Adam(model_c.parameters(), lr=1e-3, weight_decay=1e-5)

    best_val_ndcg_c = 0.0
    best_epoch_c = 0
    patience_c = 6
    patience_cnt_c = 0
    history_c = []

    for epoch in range(1, 25):
        model_c.train()
        train_loss = 0.0
        for u, pos_i, neg_i in bpr_loader:
            u, pos_i, neg_i = u.to(device), pos_i.to(device), neg_i.to(device)
            optimizer_c.zero_grad()
            pos_logits = model_c(u, pos_i, mm_tensor[pos_i])
            neg_logits = model_c(u, neg_i, mm_tensor[neg_i])
            
            # BPR Loss: -ln(sigmoid(pos_logits - neg_logits)) = softplus(-(pos_logits - neg_logits))
            diff = pos_logits - neg_logits
            loss = torch.mean(torch.nn.functional.softplus(-diff))
            
            loss.backward()
            optimizer_c.step()
            train_loss += loss.item() * len(u)
        train_loss /= len(bpr_loader.dataset)

        val_mets = evaluate_ranking(model_c, val_students, train_interactions, val_positives, mm_tensor, num_courses, device)
        val_ndcg = val_mets['NDCG@5']

        history_c.append({'epoch': epoch, 'train_loss': train_loss, 'val_ndcg': val_ndcg, 'val_hr': val_mets['Hit Rate@5']})
        print(f"Epoch {epoch:02d} | Train Loss: {train_loss:.4f} | Val NDCG@5: {val_ndcg*100:.2f}% | Val HR@5: {val_mets['Hit Rate@5']*100:.2f}%")

        if val_ndcg > best_val_ndcg_c:
            best_val_ndcg_c = val_ndcg
            best_epoch_c = epoch
            patience_cnt_c = 0
            torch.save(model_c.state_dict(), os.path.join(output_dir, 'ncf_exp_c_bpr.pt'))
        else:
            patience_cnt_c += 1
            if patience_cnt_c >= patience_c:
                print(f"Early stopping at epoch {epoch}. Best epoch was {best_epoch_c} (Val NDCG: {best_val_ndcg_c*100:.2f}%)")
                break

    model_c.load_state_dict(torch.load(os.path.join(output_dir, 'ncf_exp_c_bpr.pt'), map_location=device))
    rank_c = evaluate_ranking(model_c, test_students, train_interactions, test_positives, mm_tensor, num_courses, device)
    cls_c = evaluate_classification(model_c, val_users, val_items, val_targets, test_users, test_items, test_targets, mm_tensor)
    pd.DataFrame(history_c).to_csv(os.path.join(output_dir, 'ncf_exp_c_history.csv'), index=False)

    all_results.append({
        'Experiment': 'Exp C: Pairwise BPR Ranking',
        'Checkpoint': 'results/ncf_experiments/ncf_exp_c_bpr.pt',
        'Objective': 'Pairwise BPR Loss (Ranking Oriented)',
        'Neg_Ratio': 1,
        **cls_c,
        **rank_c
    })

    # =========================================================================
    # BASELINES
    # =========================================================================
    pos_train = train_df[train_df['target'] == 1]
    pop_counts = pos_train['course_idx'].value_counts().to_dict()
    sorted_by_pop = sorted(np.arange(num_courses), key=lambda c: pop_counts.get(c, 0), reverse=True)
    pop_recs = {}
    for s_idx in test_students:
        interacted = train_interactions.get(s_idx, set())
        pop_recs[s_idx] = [c for c in sorted_by_pop if c not in interacted][:5]
    pop_mets = calculate_metrics(pop_recs, test_positives, k=5)

    all_results.append({
        'Experiment': 'Popularity Baseline',
        'Checkpoint': 'N/A',
        'Objective': 'Global Item Frequency',
        'Neg_Ratio': 0,
        'Selected_Threshold': np.nan,
        'Val_Macro_F1': np.nan,
        'Accuracy': np.nan,
        'Precision': np.nan,
        'Recall': np.nan,
        'Specificity': np.nan,
        'F1': np.nan,
        'Macro_F1': np.nan,
        'Balanced_Accuracy': np.nan,
        'ROC_AUC': np.nan,
        'PR_AUC': np.nan,
        'TN': np.nan,
        'FP': np.nan,
        'FN': np.nan,
        'TP': np.nan,
        **pop_mets
    })

    # Save summary table
    df_res = pd.DataFrame(all_results)
    df_res.to_csv(os.path.join(output_dir, 'ncf_experiments_comparison.csv'), index=False)

    print("\n" + "=" * 105)
    print("NCF EXPERIMENTS SUMMARY COMPARISON")
    print("=" * 105)
    print(f"{'Experiment':<35} {'P@5':<9} {'R@5':<9} {'NDCG@5':<9} {'HR@5':<9} {'Acc':<8} {'F1':<8} {'Macro-F1'}")
    print("-" * 105)
    for r in all_results:
        acc_s = f"{r['Accuracy']*100:>5.2f}%" if pd.notna(r['Accuracy']) else "  N/A  "
        f1_s = f"{r['F1']*100:>5.2f}%" if pd.notna(r['F1']) else "  N/A  "
        mf1_s = f"{r['Macro_F1']*100:>5.2f}%" if pd.notna(r['Macro_F1']) else "  N/A  "
        print(f"{r['Experiment']:<35} {r['Precision@5']*100:>5.2f}%   {r['Recall@5']*100:>5.2f}%   {r['NDCG@5']*100:>5.2f}%   {r['Hit Rate@5']*100:>5.2f}%   {acc_s:<8} {f1_s:<8} {mf1_s}")
    print("=" * 105)

if __name__ == '__main__':
    main()
