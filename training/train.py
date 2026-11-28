import os
import sys

# Ensure UTF-8 output on Windows console
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import time
import json
import psutil
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
import matplotlib.pyplot as plt
import threading

from training.dataset import FERDataset, get_transforms, compute_class_weights, CLASS_NAMES
from training.model import get_model

_STOP_EVENT = threading.Event()
_TRAINING_LOCK = threading.Lock()
_TRAINING_THREAD = None

_TRAINING_STATE = {
    "is_training": False,
    "status": "Ready",
    "epoch": 12,
    "max_epochs": 12,
    "step": 451,
    "total_steps": 451,
    "train_loss": 1.3003,
    "train_acc": 52.79,
    "val_loss": 1.1094,
    "val_acc": 57.43,
    "best_val_acc": 57.43,
    "best_epoch": 12,
    "lr": 0.001,
    "device": "CPU",
    "ram_gb": 7.28,
    "message": "Model ready & trained"
}

def get_training_state():
    with _TRAINING_LOCK:
        if not _TRAINING_STATE["is_training"] and os.path.exists("results/training_history.json"):
            try:
                with open("results/training_history.json", "r", encoding="utf-8") as f:
                    h = json.load(f)
                    if h.get("epoch"):
                        idx = len(h["epoch"]) - 1
                        _TRAINING_STATE["epoch"] = h["epoch"][idx]
                        _TRAINING_STATE["train_loss"] = h["train_loss"][idx]
                        _TRAINING_STATE["train_acc"] = h["train_acc"][idx]
                        _TRAINING_STATE["val_loss"] = h["val_loss"][idx]
                        _TRAINING_STATE["val_acc"] = h["val_acc"][idx]
                        _TRAINING_STATE["best_val_acc"] = max(h["val_acc"])
                        _TRAINING_STATE["best_epoch"] = h["epoch"][h["val_acc"].index(_TRAINING_STATE["best_val_acc"])]
            except Exception:
                pass
        return dict(_TRAINING_STATE)

def stop_training_job():
    global _STOP_EVENT
    _STOP_EVENT.set()
    with _TRAINING_LOCK:
        _TRAINING_STATE["message"] = "Stop signal sent to pipeline..."
        _TRAINING_STATE["status"] = "Stopping"
    return {"ok": True, "msg": "Stop signal sent to training pipeline"}

def start_training_job(max_epochs=12):
    global _TRAINING_THREAD, _STOP_EVENT
    with _TRAINING_LOCK:
        if _TRAINING_STATE["is_training"]:
            return {"ok": False, "msg": "Training is already in progress"}
        _STOP_EVENT.clear()
        _TRAINING_STATE["is_training"] = True
        _TRAINING_STATE["status"] = "Running"
        _TRAINING_STATE["max_epochs"] = max_epochs
        _TRAINING_STATE["message"] = "Training started"

    def _worker():
        try:
            train_system(max_epochs=max_epochs)
        except Exception as e:
            with _TRAINING_LOCK:
                _TRAINING_STATE["is_training"] = False
                _TRAINING_STATE["status"] = "Error"
                _TRAINING_STATE["message"] = str(e)
        finally:
            with _TRAINING_LOCK:
                _TRAINING_STATE["is_training"] = False
                if _TRAINING_STATE["status"] != "Error":
                    _TRAINING_STATE["status"] = "Completed" if not _STOP_EVENT.is_set() else "Stopped"

    _TRAINING_THREAD = threading.Thread(target=_worker, daemon=True)
    _TRAINING_THREAD.start()
    return {"ok": True, "msg": "Training started in background"}

def train_system(max_epochs=12):
    print("="*75, flush=True)
    print("STARTING FULL OPTIMIZED CPU TRAINING - REAL FACE EXPRESSION AI", flush=True)
    print("="*75, flush=True)
    
    # Configure CPU threading for Intel Core i5-7300U (2 cores / 4 threads)
    torch.set_num_threads(4)
    device = torch.device("cpu")
    print(f"Device: {device} | PyTorch CPU Threads: {torch.get_num_threads()}", flush=True)
    
    # Paths & Dirs
    train_manifest = "dataset/splits/train.txt"
    val_manifest = "dataset/splits/val.txt"
    test_manifest = "dataset/splits/test.txt"
    
    os.makedirs("models", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    
    # Hyperparameters optimized for i5-7300U / 8GB RAM
    batch_size = 64
    learning_rate = 0.001
    weight_decay = 1e-4
    early_stopping_patience = 4
    
    # Datasets and Loaders
    print("\n[DATASET SETUP]", flush=True)
    train_dataset = FERDataset(train_manifest, transform=get_transforms(48, augment=True))
    val_dataset = FERDataset(val_manifest, transform=get_transforms(48, augment=False))
    
    print(f"  Training samples:   {len(train_dataset):,}", flush=True)
    print(f"  Validation samples: {len(val_dataset):,}", flush=True)
    print(f"  Classes ({len(CLASS_NAMES)}): {CLASS_NAMES}", flush=True)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=0, 
        pin_memory=False
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=0, 
        pin_memory=False
    )
    
    # Class weights for balanced loss
    class_weights = compute_class_weights(train_manifest, num_classes=len(CLASS_NAMES)).to(device)
    print("  Calculated Class Imbalance Weights:", flush=True)
    for cname, w in zip(CLASS_NAMES, class_weights):
        print(f"    - {cname:<10}: {w.item():.2f}", flush=True)
        
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    # Model
    model = get_model(num_classes=len(CLASS_NAMES), in_channels=1).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n[MODEL SETUP] Compact FERNet initialized with {total_params:,} parameters.", flush=True)
    
    # Optimizer & Scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2, min_lr=1e-5)
    
    history = {
        "epoch": [],
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "epoch_time": [],
        "lr": [],
        "ram_gb": []
    }
    
    best_val_acc = 0.0
    best_epoch = 0
    patience_counter = 0
    start_epoch = 1
    best_model_path = "models/best_model.pt"
    final_model_path = "models/final_model.pt"
    latest_checkpoint_path = "checkpoints/latest_checkpoint.pt"
    
    # Check for existing checkpoint to resume
    if os.path.exists(latest_checkpoint_path):
        try:
            ckpt = torch.load(latest_checkpoint_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            start_epoch = ckpt["epoch"] + 1
            if "history" in ckpt:
                history = ckpt["history"]
            best_val_acc = max(history["val_acc"]) if history["val_acc"] else ckpt.get("val_acc", 0.0)
            best_epoch = history["epoch"][history["val_acc"].index(best_val_acc)] if history["val_acc"] else ckpt["epoch"]
            print(f"[CHECKPOINT RESUMED] Resuming training from Epoch {start_epoch} (Prior Best Val Acc: {best_val_acc:.2f}% at Epoch {best_epoch})", flush=True)
        except Exception as e:
            print(f"[CHECKPOINT RESUME WARNING] Could not load checkpoint ({e}), starting fresh.", flush=True)
            start_epoch = 1
    
    total_start_time = time.time()
    total_batches = len(train_loader)
    
    print("\n" + "="*84, flush=True)
    print(f"{'Epoch':<7} | {'Tr Loss':<9} | {'Tr Acc %':<9} | {'Val Loss':<9} | {'Val Acc %':<10} | {'LR':<9} | {'RAM (GB)':<9} | {'Time':<7}", flush=True)
    print("="*84, flush=True)
    
    # Print past epochs if resumed
    for i in range(len(history["epoch"])):
        ep = history["epoch"][i]
        tl = history["train_loss"][i]
        ta = history["train_acc"][i]
        vl = history["val_loss"][i]
        va = history["val_acc"][i]
        cur_lr = history["lr"][i]
        rg = history["ram_gb"][i]
        tm = history["epoch_time"][i]
        print(f"--> Epoch {ep:<2} | {tl:<9.4f} | {ta:<9.2f} | {vl:<9.4f} | {va:<10.2f} | {cur_lr:<9.6f} | {rg:<9.2f} | {tm:<6.1f}s", flush=True)
    
    for epoch in range(start_epoch, max_epochs + 1):
        epoch_start_time = time.time()
        
        # --- TRAINING PHASE ---
        model.train()
        running_train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            if _STOP_EVENT.is_set():
                print("\n[STOP REQUEST RECEIVED] Exiting training loop...", flush=True)
                break
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            
            # Gradient clipping for numerical stability on CPU
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            
            running_train_loss += loss.item() * images.size(0)
            preds = torch.argmax(outputs, dim=1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)
            
            if (batch_idx + 1) % 25 == 0 or (batch_idx + 1) == total_batches:
                current_batch_acc = (train_correct / train_total) * 100.0
                current_batch_loss = running_train_loss / train_total
                ram_now = psutil.virtual_memory().used / (1024**3)
                with _TRAINING_LOCK:
                    _TRAINING_STATE["epoch"] = epoch
                    _TRAINING_STATE["step"] = batch_idx + 1
                    _TRAINING_STATE["total_steps"] = total_batches
                    _TRAINING_STATE["train_loss"] = round(current_batch_loss, 4)
                    _TRAINING_STATE["train_acc"] = round(current_batch_acc, 2)
                    _TRAINING_STATE["ram_gb"] = round(ram_now, 2)
                    _TRAINING_STATE["status"] = f"Epoch {epoch}/{max_epochs} (Batch {batch_idx+1}/{total_batches})"
                print(f"  [Epoch {epoch:02d}/{max_epochs:02d}] Step [{batch_idx+1:03d}/{total_batches:03d}] Loss: {current_batch_loss:.4f} | Acc: {current_batch_acc:.1f}% | RAM: {ram_now:.2f}GB", flush=True)
            
        epoch_train_loss = running_train_loss / max(1, train_total)
        epoch_train_acc = (train_correct / max(1, train_total)) * 100.0
        
        # --- VALIDATION PHASE ---
        model.eval()
        running_val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                running_val_loss += loss.item() * images.size(0)
                preds = torch.argmax(outputs, dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
                
        epoch_val_loss = running_val_loss / val_total
        epoch_val_acc = (val_correct / val_total) * 100.0
        
        epoch_duration = time.time() - epoch_start_time
        current_lr = optimizer.param_groups[0]['lr']
        ram_used_gb = psutil.virtual_memory().used / (1024**3)
        
        # Update Scheduler
        scheduler.step(epoch_val_acc)
        
        # Record history
        history["epoch"].append(epoch)
        history["train_loss"].append(round(epoch_train_loss, 4))
        history["train_acc"].append(round(epoch_train_acc, 2))
        history["val_loss"].append(round(epoch_val_loss, 4))
        history["val_acc"].append(round(epoch_val_acc, 2))
        history["epoch_time"].append(round(epoch_duration, 1))
        history["lr"].append(current_lr)
        history["ram_gb"].append(round(ram_used_gb, 2))
        
        print(f"--> Epoch {epoch:<2} | {epoch_train_loss:<9.4f} | {epoch_train_acc:<9.2f} | {epoch_val_loss:<9.4f} | {epoch_val_acc:<10.2f} | {current_lr:<9.6f} | {ram_used_gb:<9.2f} | {epoch_duration:<6.1f}s", flush=True)
        
        # Save latest checkpoint
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_acc": epoch_val_acc,
            "val_loss": epoch_val_loss,
            "class_names": CLASS_NAMES,
            "history": history
        }, latest_checkpoint_path)
        
        # Save best model
        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            best_epoch = epoch
            patience_counter = 0
            
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_acc": epoch_val_acc,
                "val_loss": epoch_val_loss,
                "class_names": CLASS_NAMES,
                "image_size": 48,
                "channels": 1,
                "architecture": "CompactFERNet"
            }, best_model_path)
            print(f"    [*] NEW BEST MODEL: Epoch {epoch} Val Acc: {best_val_acc:.2f}% saved to {best_model_path}", flush=True)
        else:
            patience_counter += 1
            if patience_counter >= early_stopping_patience:
                print(f"\n[EARLY STOPPING TRIGGERED] Validation accuracy did not improve for {early_stopping_patience} consecutive epochs.", flush=True)
                print(f"Best model was at Epoch {best_epoch} with Val Acc: {best_val_acc:.2f}%.", flush=True)
                break

        with _TRAINING_LOCK:
            _TRAINING_STATE["val_loss"] = round(epoch_val_loss, 4)
            _TRAINING_STATE["val_acc"] = round(epoch_val_acc, 2)
            _TRAINING_STATE["best_val_acc"] = round(best_val_acc, 2)
            _TRAINING_STATE["best_epoch"] = best_epoch
            _TRAINING_STATE["status"] = f"Completed Epoch {epoch}/{max_epochs}"
            _TRAINING_STATE["message"] = f"Epoch {epoch}: Val Acc {epoch_val_acc:.2f}% | Best: {best_val_acc:.2f}%"

        if _STOP_EVENT.is_set():
            print("\n[TRAINING STOPPED BY USER REQUEST]", flush=True)
            break

    total_training_duration = time.time() - total_start_time
    print("="*84, flush=True)
    print(f"Training Complete in {total_training_duration/60:.2f} minutes.", flush=True)
    print(f"Best Epoch: {best_epoch} with Validation Accuracy: {best_val_acc:.2f}%\n", flush=True)
    
    # Save final model
    torch.save({
        "epoch": len(history["epoch"]),
        "model_state_dict": model.state_dict(),
        "val_acc": history["val_acc"][-1] if history["val_acc"] else 0.0,
        "class_names": CLASS_NAMES,
        "image_size": 48,
        "channels": 1,
        "architecture": "CompactFERNet"
    }, final_model_path)
    
    # Save training history JSON
    with open("results/training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
        
    # Generate Training Visualizations
    generate_training_plots(history)

    with _TRAINING_LOCK:
        _TRAINING_STATE["is_training"] = False
        _TRAINING_STATE["status"] = "Ready" if not _STOP_EVENT.is_set() else "Stopped"
        _TRAINING_STATE["message"] = f"Done. Best Val Acc: {best_val_acc:.2f}% (Epoch {best_epoch})"

def generate_training_plots(history):
    epochs = history["epoch"]
    
    # 1. Training & Validation Loss Plot
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_loss"], 'b-o', label='Training Loss')
    plt.plot(epochs, history["val_loss"], 'r-s', label='Validation Loss')
    plt.title('Training & Validation Loss per Epoch', fontsize=14)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Cross-Entropy Loss', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/training_loss.png", dpi=300)
    plt.savefig("training_loss.png", dpi=300)
    plt.close()
    
    # 2. Validation Loss isolated
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["val_loss"], 'r-s', label='Validation Loss')
    plt.title('Validation Loss Progression', fontsize=14)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/validation_loss.png", dpi=300)
    plt.savefig("validation_loss.png", dpi=300)
    plt.close()
    
    # 3. Accuracy Plot
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_acc"], 'b-o', label='Training Accuracy')
    plt.plot(epochs, history["val_acc"], 'g-^', label='Validation Accuracy')
    plt.title('Training & Validation Accuracy (%)', fontsize=14)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/accuracy.png", dpi=300)
    plt.savefig("accuracy.png", dpi=300)
    plt.close()
    
    print("[PLOTS GENERATED] Saved training_loss.png, validation_loss.png, and accuracy.png.", flush=True)

if __name__ == "__main__":
    train_system()
