import os
import random
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from models.mmgcn import MMGCN

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def build_normalized_adj(df, num_students, num_courses):
    """
    Builds the normalized adjacency matrix D^{-1/2} A D^{-1/2}
    where A is the interaction graph + self connections.
    Constructed ONLY from positive interactions in the training set.
    """
    pos_df = df[df['target'] == 1]
    
    # Bipartite interaction matrix R
    R = sp.dok_matrix((num_students, num_courses), dtype=np.float32)
    for _, row in pos_df.iterrows():
        R[int(row['student_idx']), int(row['course_idx'])] = 1.0
    R = R.tolil()
    
    # Full adjacency matrix A
    adj_mat = sp.dok_matrix((num_students + num_courses, num_students + num_courses), dtype=np.float32)
    adj_mat = adj_mat.tolil()
    adj_mat[:num_students, num_students:] = R
    adj_mat[num_students:, :num_students] = R.T
    adj_mat = adj_mat.todok()
    
    # Add self connections
    adj_mat = adj_mat + sp.eye(adj_mat.shape[0])
    
    # Normalize
    rowsum = np.array(adj_mat.sum(axis=1))
    d_inv_sqrt = np.power(rowsum, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    
    norm_adj = d_mat_inv_sqrt.dot(adj_mat).dot(d_mat_inv_sqrt)
    
    # Convert to sparse tensor
    coo = norm_adj.tocoo().astype(np.float32)
    indices = torch.from_numpy(np.vstack((coo.row, coo.col)).astype(np.int64))
    values = torch.from_numpy(coo.data)
    shape = torch.Size(coo.shape)
    
    return torch.sparse_coo_tensor(indices, values, shape)

def main():
    set_seed(42)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("============================================================")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU name: {torch.cuda.get_device_name(0)}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA availability: {torch.cuda.is_available()}")
    print("============================================================")

    # 1. Load Data
    data_dir = 'data'
    features_dir = 'features'
    
    train_df = pd.read_csv(os.path.join(data_dir, 'train_interactions.csv'))
    val_df = pd.read_csv(os.path.join(data_dir, 'val_interactions.csv'))
    
    num_students = 1000
    num_courses = 500
    
    multimodal_features = np.load(os.path.join(features_dir, 'multimodal_course_features.npy'))
    multimodal_features = torch.FloatTensor(multimodal_features).to(device)

    # 2. Build Global Graph from Training Data
    print("Constructing global graph from training interactions...")
    norm_adj = build_normalized_adj(train_df, num_students, num_courses).to(device)

    # 3. Prepare DataLoaders
    def prepare_tensors(df):
        users = torch.LongTensor(df['student_idx'].values)
        items = torch.LongTensor(df['course_idx'].values)
        targets = torch.FloatTensor(df['target'].values)
        return TensorDataset(users, items, targets)

    train_dataset = prepare_tensors(train_df)
    val_dataset = prepare_tensors(val_df)

    train_loader = DataLoader(train_dataset, batch_size=512, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=512, shuffle=False)

    # 4. Calculate Class Weights
    num_pos = (train_df['target'] == 1).sum()
    num_neg = (train_df['target'] == 0).sum()
    pos_weight = torch.tensor([num_neg / num_pos], dtype=torch.float32).to(device)
    print(f"Class weighting (pos_weight): {pos_weight.item():.4f}")

    # 5. Initialize Model
    model = MMGCN(num_students=num_students, num_courses=num_courses, multimodal_dim=1408, emb_dim=128)
    model = model.to(device)
    
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)

    # 6. Training Loop
    epochs = 30
    best_val_f1 = 0.0
    history = []

    print("Starting Training...")
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        
        for u, i, targets in train_loader:
            u, i, targets = u.to(device), i.to(device), targets.to(device)
            
            optimizer.zero_grad()
            logits = model(norm_adj, multimodal_features, u, i)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * len(targets)
            
        train_loss /= len(train_loader.dataset)
        
        # Validation
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_targets = []
        
        with torch.no_grad():
            for u, i, targets in val_loader:
                u, i, targets = u.to(device), i.to(device), targets.to(device)
                
                logits = model(norm_adj, multimodal_features, u, i)
                loss = criterion(logits, targets)
                val_loss += loss.item() * len(targets)
                
                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).float()
                
                all_preds.extend(preds.cpu().numpy())
                all_targets.extend(targets.cpu().numpy())
                
        val_loss /= len(val_loader.dataset)
        
        val_acc = accuracy_score(all_targets, all_preds)
        val_prec = precision_score(all_targets, all_preds, zero_division=0)
        val_rec = recall_score(all_targets, all_preds, zero_division=0)
        val_f1 = f1_score(all_targets, all_preds, zero_division=0)
        
        history.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_accuracy': val_acc,
            'val_precision': val_prec,
            'val_recall': val_rec,
            'val_f1': val_f1
        })
        
        print(f"Epoch {epoch:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"Val Acc: {val_acc:.4f} | Prec: {val_prec:.4f} | Rec: {val_rec:.4f} | F1: {val_f1:.4f}")
        
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), 'mmgcn_final_model.pt')
            print(f"  -> Saved best model (Val F1: {best_val_f1:.4f})")

    # Save History
    history_df = pd.DataFrame(history)
    history_df.to_csv('mmgcn_training_history.csv', index=False)
    print("Training complete. History saved to mmgcn_training_history.csv")

if __name__ == '__main__':
    main()
