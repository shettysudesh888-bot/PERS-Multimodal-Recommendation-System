import os
import sys
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix
)
from sklearn.preprocessing import normalize

# Ensure local imports work
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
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
    print("TRAINING CORRECTED MULTIMODAL TRANSFORMER")
    print(f"Device: {device}")
    print("============================================================")

    # 1. Load Data
    data_dir = 'data'
    features_dir = 'features'

    train_df = pd.read_csv(os.path.join(data_dir, 'train_interactions.csv'))
    val_df = pd.read_csv(os.path.join(data_dir, 'val_interactions.csv'))

    num_students = 1000
    num_courses = 500

    # 2. Consistent Feature Preprocessing
    # In the original pipeline, text is already L2-normalized, but audio and video were
    # raw (audio: [-78.8, 25.4], video: [0.0, 7.1]). We apply L2-normalization to audio
    # and video so that all modalities have unit Euclidean norm, exactly matching
    # multimodal_course_features.npy.
    text_feat = np.load(os.path.join(features_dir, 'text_embeddings.npy'))  # (500, 384)
    audio_feat = np.load(os.path.join(features_dir, 'audio_features.npy')) # (500, 512)
    video_feat = np.load(os.path.join(features_dir, 'video_features.npy')) # (500, 512)

    norm_audio = normalize(audio_feat, norm='l2', axis=1)
    norm_video = normalize(video_feat, norm='l2', axis=1)

    text_tensor = torch.FloatTensor(text_feat).to(device)
    audio_tensor = torch.FloatTensor(norm_audio).to(device)
    video_tensor = torch.FloatTensor(norm_video).to(device)

    # 3. Prepare DataLoaders
    def prepare_tensors(df):
        users = torch.LongTensor(df['student_idx'].values)
        items = df['course_idx'].values
        batch_text = text_tensor[items]
        batch_audio = audio_tensor[items]
        batch_video = video_tensor[items]
        targets = torch.FloatTensor(df['target'].values)
        return TensorDataset(users, batch_text, batch_audio, batch_video, targets)

    train_dataset = prepare_tensors(train_df)
    val_dataset = prepare_tensors(val_df)

    train_loader = DataLoader(train_dataset, batch_size=512, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=512, shuffle=False)

    # 4. Class Weighting Justification:
    # Training set has 21,005 positive and 2,995 negative labels (87.5% positive).
    # Setting pos_weight = num_neg / num_pos = 2995 / 21005 = 0.14258 mathematically
    # balances the total loss contribution of the positive and negative classes:
    #   Total pos weight = 21,005 * (2995/21005) = 2,995
    #   Total neg weight = 2,995 * 1.0 = 2,995
    num_pos = (train_df['target'] == 1).sum()
    num_neg = (train_df['target'] == 0).sum()
    pos_weight = torch.tensor([num_neg / num_pos], dtype=torch.float32).to(device)
    print(f"Class weighting (pos_weight): {pos_weight.item():.4f}")

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # 5. Model & Optimizer
    model = MultimodalTransformer(num_students=num_students).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

    # 6. Training with Early Stopping & Validation Loss Monitoring
    epochs = 30
    best_val_loss = float('inf')
    best_epoch = 0
    patience = 6
    patience_counter = 0
    history = []

    print("\nStarting Training...")
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0

        for u, t_feat, a_feat, v_feat, targets in train_loader:
            u = u.to(device)
            t_feat = t_feat.to(device)
            a_feat = a_feat.to(device)
            v_feat = v_feat.to(device)
            targets = targets.to(device)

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
        all_logits = []
        all_targets = []

        with torch.no_grad():
            for u, t_feat, a_feat, v_feat, targets in val_loader:
                u = u.to(device)
                t_feat = t_feat.to(device)
                a_feat = a_feat.to(device)
                v_feat = v_feat.to(device)
                targets = targets.to(device)

                logits = model(u, t_feat, a_feat, v_feat)
                loss = criterion(logits, targets)
                val_loss += loss.item() * len(targets)

                all_logits.extend(logits.cpu().numpy())
                all_targets.extend(targets.cpu().numpy())

        val_loss /= len(val_loader.dataset)

        all_logits = np.array(all_logits)
        all_targets = np.array(all_targets)
        probs = 1.0 / (1.0 + np.exp(-all_logits))
        preds = (probs > 0.5).astype(int)

        val_acc = accuracy_score(all_targets, preds)
        val_prec = precision_score(all_targets, preds, zero_division=0)
        val_rec = recall_score(all_targets, preds, zero_division=0)
        val_f1 = f1_score(all_targets, preds, zero_division=0)
        val_macro_f1 = f1_score(all_targets, preds, average='macro', zero_division=0)
        val_auc = roc_auc_score(all_targets, probs)
        val_pr_auc = average_precision_score(all_targets, probs)
        cm = confusion_matrix(all_targets, preds)

        history.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_accuracy': val_acc,
            'val_precision': val_prec,
            'val_recall': val_rec,
            'val_f1': val_f1,
            'val_macro_f1': val_macro_f1,
            'val_auc': val_auc,
            'val_pr_auc': val_pr_auc,
            'val_tn': int(cm[0, 0]),
            'val_fp': int(cm[0, 1]),
            'val_fn': int(cm[1, 0]),
            'val_tp': int(cm[1, 1])
        })

        print(f"Epoch {epoch:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"AUC: {val_auc:.4f} | Macro-F1: {val_macro_f1:.4f} | TN: {cm[0,0]}, FP: {cm[0,1]}, FN: {cm[1,0]}, TP: {cm[1,1]}")

        # Checkpoint selection strictly based on minimum validation loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            torch.save(model.state_dict(), 'transformer_corrected_model.pt')
            print(f"  -> Saved best model checkpoint (Val Loss: {best_val_loss:.4f} at Epoch {epoch})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered after {patience} epochs without validation loss improvement.")
                break

    # Save History
    history_df = pd.DataFrame(history)
    history_df.to_csv('transformer_corrected_training_history.csv', index=False)
    print(f"\nTraining complete. Best checkpoint saved at Epoch {best_epoch} with Val Loss {best_val_loss:.4f}.")
    print("History saved to transformer_corrected_training_history.csv")

if __name__ == '__main__':
    main()
