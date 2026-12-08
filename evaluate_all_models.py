import os
import sys
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from collections import defaultdict
from torch.utils.data import DataLoader, TensorDataset

# Import models
from models.mmgcn import MMGCN
from models.multimodal_transformer import MultimodalTransformer
from models.ncf import MultimodalNCF

# We need the build_normalized_adj function for MMGCN
# It's in train_mmgcn.py, but to avoid any unwanted script execution during import, 
# I will redefine it here cleanly.
import scipy.sparse as sp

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
            dcg += 1 / np.log2(i + 2)
    for i in range(min(k, len(positive_items))):
        idcg += 1 / np.log2(i + 2)
    if idcg == 0:
        return 0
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

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("============================================================")
    print("MODEL EVALUATION")
    print("============================================================")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("============================================================\n")

    base_dir = '.'
    
    # 1. Verification
    required_files = [
        'data/train_interactions.csv',
        'data/test_interactions.csv',
        'features/text_embeddings.npy',
        'features/audio_features.npy',
        'features/video_features.npy',
        'features/multimodal_course_features.npy',
        'mmgcn_final_model.pt',
        'transformer_final_model.pt',
        'ncf_final_model.pt'
    ]
    for f in required_files:
        if not os.path.exists(os.path.join(base_dir, f)):
            print(f"Error: Missing required file: {f}")
            sys.exit(1)
            
    test_df = pd.read_csv(os.path.join(base_dir, 'data/test_interactions.csv'))
    train_df = pd.read_csv(os.path.join(base_dir, 'data/train_interactions.csv'))
    
    if len(test_df) != 3000:
        print(f"Error: Test interactions expected 3000, got {len(test_df)}")
        sys.exit(1)
        
    mm_feat = np.load(os.path.join(base_dir, 'features/multimodal_course_features.npy'))
    if mm_feat.shape != (500, 1408):
        print(f"Error: Multimodal features shape expected (500, 1408), got {mm_feat.shape}")
        sys.exit(1)

    # 2. Load Features
    num_students = 1000
    num_courses = 500
    
    text_feat = torch.FloatTensor(np.load(os.path.join(base_dir, 'features/text_embeddings.npy'))).to(device)
    audio_feat = torch.FloatTensor(np.load(os.path.join(base_dir, 'features/audio_features.npy'))).to(device)
    video_feat = torch.FloatTensor(np.load(os.path.join(base_dir, 'features/video_features.npy'))).to(device)
    multimodal_feat = torch.FloatTensor(mm_feat).to(device)
    
    norm_adj = build_normalized_adj(train_df, num_students, num_courses).to(device)
    
    # Common Evaluation Setup
    users = torch.LongTensor(test_df['student_idx'].values).to(device)
    items = torch.LongTensor(test_df['course_idx'].values).to(device)
    targets = test_df['target'].values
    
    train_interactions = defaultdict(set)
    for _, row in train_df.iterrows():
        train_interactions[int(row['student_idx'])].add(int(row['course_idx']))
        
    test_positives = defaultdict(set)
    pos_test_df = test_df[test_df['target'] == 1]
    for _, row in pos_test_df.iterrows():
        test_positives[int(row['student_idx'])].add(int(row['course_idx']))
    test_students = list(test_positives.keys())

    results = []

    def evaluate_model(name, model, eval_func, rec_func):
        print(f"Evaluating {name}...")
        model.eval()
        with torch.no_grad():
            # Classification
            all_preds = []
            acc, prec, rec, f1 = eval_func(model, users, items, targets)
            
            # Recommendation
            recommendations = {}
            for student_idx in test_students:
                scores = rec_func(model, student_idx)
                
                # Exclude training interactions
                interacted = list(train_interactions.get(student_idx, set()))
                scores[interacted] = -np.inf
                
                top_k = np.argsort(scores)[::-1][:5]
                recommendations[student_idx] = top_k.tolist()
                
            rec_mets = calculate_metrics(recommendations, test_positives, k=5)
            
            results.append({
                'Model': name,
                'Accuracy': acc,
                'Precision': prec,
                'Recall': rec,
                'F1': f1,
                'Precision@5': rec_mets['Precision@5'],
                'Recall@5': rec_mets['Recall@5'],
                'NDCG@5': rec_mets['NDCG@5'],
                'Hit Rate@5': rec_mets['Hit Rate@5']
            })

    # ==========================
    # Evaluate MMGCN
    # ==========================
    mmgcn = MMGCN(num_students, num_courses, 1408, 128)
    mmgcn.load_state_dict(torch.load('mmgcn_final_model.pt', map_location=device))
    mmgcn = mmgcn.to(device)
    
    def eval_mmgcn(model, users, items, targets):
        logits = model(norm_adj, multimodal_feat, users, items)
        preds = (torch.sigmoid(logits).cpu().numpy() > 0.5).astype(int)
        return (accuracy_score(targets, preds), precision_score(targets, preds, zero_division=0),
                recall_score(targets, preds, zero_division=0), f1_score(targets, preds, zero_division=0))
                
    def rec_mmgcn(model, student_idx):
        u_emb, i_emb = model.get_embeddings(norm_adj, multimodal_feat)
        u_tensor = torch.LongTensor([student_idx] * num_courses).to(device)
        i_tensor = torch.LongTensor(np.arange(num_courses)).to(device)
        concat_emb = torch.cat([u_emb[u_tensor], i_emb[i_tensor]], dim=1)
        logits = model.predictor(concat_emb).squeeze(1)
        return torch.sigmoid(logits).cpu().numpy()

    evaluate_model('MMGCN', mmgcn, eval_mmgcn, rec_mmgcn)

    # ==========================
    # Evaluate Transformer
    # ==========================
    transformer = MultimodalTransformer(num_students=num_students)
    transformer.load_state_dict(torch.load('transformer_final_model.pt', map_location=device))
    transformer = transformer.to(device)
    
    def eval_trans(model, users, items, targets):
        batch_t = text_feat[items]
        batch_a = audio_feat[items]
        batch_v = video_feat[items]
        logits = model(users, batch_t, batch_a, batch_v)
        preds = (torch.sigmoid(logits).cpu().numpy() > 0.5).astype(int)
        return (accuracy_score(targets, preds), precision_score(targets, preds, zero_division=0),
                recall_score(targets, preds, zero_division=0), f1_score(targets, preds, zero_division=0))
                
    def rec_trans(model, student_idx):
        u_tensor = torch.LongTensor([student_idx] * num_courses).to(device)
        logits = model(u_tensor, text_feat, audio_feat, video_feat)
        return torch.sigmoid(logits).cpu().numpy()
        
    evaluate_model('Multimodal Transformer', transformer, eval_trans, rec_trans)

    # ==========================
    # Evaluate NCF
    # ==========================
    ncf = MultimodalNCF(num_students, num_courses)
    ncf.load_state_dict(torch.load('ncf_final_model.pt', map_location=device))
    ncf = ncf.to(device)
    
    def eval_ncf(model, users, items, targets):
        batch_mm = multimodal_feat[items]
        logits = model(users, items, batch_mm)
        preds = (torch.sigmoid(logits).cpu().numpy() > 0.5).astype(int)
        return (accuracy_score(targets, preds), precision_score(targets, preds, zero_division=0),
                recall_score(targets, preds, zero_division=0), f1_score(targets, preds, zero_division=0))
                
    def rec_ncf(model, student_idx):
        u_tensor = torch.LongTensor([student_idx] * num_courses).to(device)
        i_tensor = torch.LongTensor(np.arange(num_courses)).to(device)
        logits = model(u_tensor, i_tensor, multimodal_feat)
        return torch.sigmoid(logits).cpu().numpy()
        
    evaluate_model('Multimodal NCF', ncf, eval_ncf, rec_ncf)

    # ==========================
    # Display Results
    # ==========================
    print("\n====================================================================")
    print("FINAL MODEL COMPARISON")
    print("====================================================================")
    print(f"{'Model':<24} {'Accuracy':<11} {'Precision':<11} {'Recall':<11} {'F1'}")
    print("-" * 68)
    for r in results:
        print(f"{r['Model']:<24} {r['Accuracy']*100:>5.2f}%      {r['Precision']*100:>5.2f}%      {r['Recall']*100:>5.2f}%     {r['F1']*100:>5.2f}%")

    print("\n====================================================================")
    print("TOP-5 RECOMMENDATION COMPARISON")
    print("====================================================================")
    print(f"{'Model':<24} {'P@5':<11} {'R@5':<11} {'NDCG@5':<11} {'Hit Rate@5'}")
    print("-" * 68)
    for r in results:
        print(f"{r['Model']:<24} {r['Precision@5']*100:>5.2f}%      {r['Recall@5']*100:>5.2f}%      {r['NDCG@5']*100:>5.2f}%      {r['Hit Rate@5']*100:>5.2f}%")
    print("====================================================================\n")

    # Find best models
    best_acc = max(results, key=lambda x: x['Accuracy'])
    best_f1 = max(results, key=lambda x: x['F1'])
    best_p5 = max(results, key=lambda x: x['Precision@5'])
    best_r5 = max(results, key=lambda x: x['Recall@5'])
    best_n5 = max(results, key=lambda x: x['NDCG@5'])
    best_h5 = max(results, key=lambda x: x['Hit Rate@5'])

    print(f"Highest Accuracy:    {best_acc['Model']} ({best_acc['Accuracy']*100:.2f}%)")
    print(f"Highest F1:          {best_f1['Model']} ({best_f1['F1']*100:.2f}%)")
    print(f"Best Precision@5:    {best_p5['Model']} ({best_p5['Precision@5']*100:.2f}%)")
    print(f"Best Recall@5:       {best_r5['Model']} ({best_r5['Recall@5']*100:.2f}%)")
    print(f"Best NDCG@5:         {best_n5['Model']} ({best_n5['NDCG@5']*100:.2f}%)")
    print(f"Best Hit Rate@5:     {best_h5['Model']} ({best_h5['Hit Rate@5']*100:.2f}%)")

    # Save to CSV
    df = pd.DataFrame(results)
    df.to_csv('all_models_comparison.csv', index=False)
    print("\nComparison saved to all_models_comparison.csv")

if __name__ == '__main__':
    main()
