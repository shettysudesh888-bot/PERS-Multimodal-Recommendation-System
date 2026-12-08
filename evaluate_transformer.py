import os
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from collections import defaultdict
from torch.utils.data import DataLoader, TensorDataset

from models.multimodal_transformer import MultimodalTransformer
from train_transformer import set_seed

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
        f'Precision@{k}': np.mean(precisions),
        f'Recall@{k}': np.mean(recalls),
        f'NDCG@{k}': np.mean(ndcgs),
        f'Hit Rate@{k}': np.mean(hits)
    }

def main():
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    data_dir = 'data'
    features_dir = 'features'
    
    train_df = pd.read_csv(os.path.join(data_dir, 'train_interactions.csv'))
    test_df = pd.read_csv(os.path.join(data_dir, 'test_interactions.csv'))
    
    num_students = 1000
    num_courses = 500
    
    # Load features separately
    text_features = np.load(os.path.join(features_dir, 'text_embeddings.npy'))
    audio_features = np.load(os.path.join(features_dir, 'audio_features.npy'))
    video_features = np.load(os.path.join(features_dir, 'video_features.npy'))
    
    text_features = torch.FloatTensor(text_features).to(device)
    audio_features = torch.FloatTensor(audio_features).to(device)
    video_features = torch.FloatTensor(video_features).to(device)
    
    # Load model
    model = MultimodalTransformer(num_students=num_students)
    model.load_state_dict(torch.load('transformer_final_model.pt', map_location=device))
    model = model.to(device)
    model.eval()

    print("Evaluating Classification Metrics...")
    users = torch.LongTensor(test_df['student_idx'].values).to(device)
    items = torch.LongTensor(test_df['course_idx'].values).to(device)
    targets = test_df['target'].values
    
    batch_text = text_features[items]
    batch_audio = audio_features[items]
    batch_video = video_features[items]
    
    test_dataset = TensorDataset(users, batch_text, batch_audio, batch_video)
    test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False)
    
    all_preds = []
    with torch.no_grad():
        for u, t_feat, a_feat, v_feat in test_loader:
            logits = model(u, t_feat, a_feat, v_feat)
            probs = torch.sigmoid(logits).cpu().numpy()
            preds = (probs > 0.5).astype(int)
            all_preds.extend(preds)
            
    acc = accuracy_score(targets, all_preds)
    prec = precision_score(targets, all_preds, zero_division=0)
    rec = recall_score(targets, all_preds, zero_division=0)
    f1 = f1_score(targets, all_preds, zero_division=0)

    print("Evaluating Recommendation Metrics...")
    
    # 1. Map training interactions to exclude them
    train_interactions = defaultdict(set)
    for _, row in train_df.iterrows():
        train_interactions[int(row['student_idx'])].add(int(row['course_idx']))
        
    # 2. Get true positive test interactions
    test_positives = defaultdict(set)
    pos_test_df = test_df[test_df['target'] == 1]
    for _, row in pos_test_df.iterrows():
        test_positives[int(row['student_idx'])].add(int(row['course_idx']))
        
    # Find students who have at least one positive interaction in the test set
    test_students = list(test_positives.keys())
    
    recommendations = {}
    
    with torch.no_grad():
        for student_idx in test_students:
            # Reconstruct batch for this one student vs all 500 courses
            u_tensor = torch.LongTensor([student_idx] * num_courses).to(device)
            # Course features for all 500 courses
            t_feat = text_features
            a_feat = audio_features
            v_feat = video_features
            
            # Predict scores
            logits = model(u_tensor, t_feat, a_feat, v_feat)
            scores = torch.sigmoid(logits).cpu().numpy()
            
            # Exclude training interactions
            interacted_courses = list(train_interactions.get(student_idx, set()))
            scores[interacted_courses] = -np.inf # Exclude these
            
            # Get Top 5
            top_k_items = np.argsort(scores)[::-1][:5]
            recommendations[student_idx] = top_k_items.tolist()

    rec_metrics = calculate_metrics(recommendations, test_positives, k=5)

    print("\n============================================================")
    print("TRANSFORMER FINAL RESULTS")
    print("============================================================")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1:        {f1:.4f}")
    print("")
    print(f"Precision@5: {rec_metrics['Precision@5']:.4f}")
    print(f"Recall@5:    {rec_metrics['Recall@5']:.4f}")
    print(f"NDCG@5:      {rec_metrics['NDCG@5']:.4f}")
    print(f"Hit Rate@5:  {rec_metrics['Hit Rate@5']:.4f}")
    print("============================================================")

    # Save Results
    results_df = pd.DataFrame([{
        'Model': 'Multimodal Transformer',
        'Accuracy': acc,
        'Precision': prec,
        'Recall': rec,
        'F1': f1,
        'Precision@5': rec_metrics['Precision@5'],
        'Recall@5': rec_metrics['Recall@5'],
        'NDCG@5': rec_metrics['NDCG@5'],
        'Hit Rate@5': rec_metrics['Hit Rate@5']
    }])
    results_df.to_csv('transformer_final_results.csv', index=False)
    print("Results saved to transformer_final_results.csv")

if __name__ == '__main__':
    main()
