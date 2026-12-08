import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from models.multimodal_transformer import MultimodalTransformer

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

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
    
    # Load features separately
    text_features = np.load(os.path.join(features_dir, 'text_embeddings.npy'))
    audio_features = np.load(os.path.join(features_dir, 'audio_features.npy'))
    video_features = np.load(os.path.join(features_dir, 'video_features.npy'))
    
    text_features = torch.FloatTensor(text_features)
    audio_features = torch.FloatTensor(audio_features)
    video_features = torch.FloatTensor(video_features)

    # 2. Prepare DataLoaders
    def prepare_tensors(df):
        users = torch.LongTensor(df['student_idx'].values)
        items = torch.LongTensor(df['course_idx'].values)
        targets = torch.FloatTensor(df['target'].values)
        
        # Gather features for the specific courses in the batch
        batch_text = text_features[items]
        batch_audio = audio_features[items]
        batch_video = video_features[items]
        
        return TensorDataset(users, batch_text, batch_audio, batch_video, targets)

    train_dataset = prepare_tensors(train_df)
    val_dataset = prepare_tensors(val_df)

    train_loader = DataLoader(train_dataset, batch_size=512, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=512, shuffle=False)

    # 3. Calculate Class Weights
    num_pos = (train_df['target'] == 1).sum()
    num_neg = (train_df['target'] == 0).sum()
    pos_weight = torch.tensor([num_neg / num_pos], dtype=torch.float32).to(device)
    print(f"Class weighting (pos_weight): {pos_weight.item():.4f}")

    # 4. Initialize Model
    model = MultimodalTransformer(num_students=num_students)
    model = model.to(device)
    
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

    # 5. Training Loop
    epochs = 30
    best_val_f1 = 0.0
    history = []

    print("Starting Training...")
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        
        for u, t_feat, a_feat, v_feat, targets in train_loader:
            u, t_feat, a_feat, v_feat, targets = (
                u.to(device), t_feat.to(device), a_feat.to(device), 
                v_feat.to(device), targets.to(device)
            )
            
            optimizer.zero_grad()
            logits = model(u, t_feat, a_feat, v_feat)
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
            for u, t_feat, a_feat, v_feat, targets in val_loader:
                u, t_feat, a_feat, v_feat, targets = (
                    u.to(device), t_feat.to(device), a_feat.to(device), 
                    v_feat.to(device), targets.to(device)
                )
                
                logits = model(u, t_feat, a_feat, v_feat)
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
            torch.save(model.state_dict(), 'transformer_final_model.pt')
            print(f"  -> Saved best model (Val F1: {best_val_f1:.4f})")

    # Save History
    history_df = pd.DataFrame(history)
    history_df.to_csv('transformer_training_history.csv', index=False)
    print("Training complete. History saved to transformer_training_history.csv")

if __name__ == '__main__':
    main()
