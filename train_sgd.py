# train_sgd.py (prints info every epoch)
import os, time, csv, random, warnings
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.multiprocessing as mp
import torchvision, torchvision.transforms as transforms
from torch.utils.data import DataLoader
from sklearn.metrics import precision_score, recall_score, f1_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", message="The parameter 'pretrained' is deprecated")

OUTPUT_ROOT = Path("outputs100/sgd"); OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
NUM_EPOCHS = 100
BATCH_SIZE = 128
NUM_WORKERS = 4
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_MIXUP = False
MIXUP_ALPHA = 0.2
LABEL_SMOOTHING = 0.1
IMAGE_MEAN = (0.4914,0.4822,0.4465)
IMAGE_STD  = (0.247,0.243,0.261)

def seed_everything(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True

def mixup_data(x,y,alpha=MIXUP_ALPHA):
    if alpha<=0: return x,y,None,1.0
    lam = np.random.beta(alpha,alpha); idx = torch.randperm(x.size(0)).to(x.device)
    mixed = lam*x + (1-lam)*x[idx]
    return mixed, y, y[idx], lam

def mixup_criterion(crit, pred, ya, yb, lam):
    return lam * crit(pred, ya) + (1-lam) * crit(pred, yb)

class ResNet18CIFAR(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        try:
            model = torchvision.models.resnet18(weights=None)
        except Exception:
            model = torchvision.models.resnet18(pretrained=False)
        model.conv1 = nn.Conv2d(3,64,3,1,1,bias=False)
        model.maxpool = nn.Identity()
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        self.model = model
    def forward(self,x): return self.model(x)

def get_loaders(batch_size=BATCH_SIZE, workers=NUM_WORKERS):
    tr = [transforms.RandomCrop(32,padding=4), transforms.RandomHorizontalFlip()]
    try: tr.append(transforms.RandomAugment(num_ops=2, magnitude=9))
    except Exception: pass
    tr += [transforms.ToTensor(), transforms.Normalize(IMAGE_MEAN, IMAGE_STD)]
    tr.append(transforms.RandomErasing(p=0.5))
    transform_train = transforms.Compose(tr)
    transform_test = transforms.Compose([transforms.ToTensor(), transforms.Normalize(IMAGE_MEAN, IMAGE_STD)])
    train_set = torchvision.datasets.CIFAR10('./data', train=True, download=True, transform=transform_train)
    test_set  = torchvision.datasets.CIFAR10('./data', train=False, download=True, transform=transform_test)
    return DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=True), \
           DataLoader(test_set,  batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True)

def train_one_epoch(model, loader, optimizer, criterion, scaler):
    model.train(); running_loss=0.0; total=0; correct=0
    for inputs, labels in loader:
        inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
        if USE_MIXUP:
            inputs, ya, yb, lam = mixup_data(inputs, labels, MIXUP_ALPHA)
        optimizer.zero_grad()
        with torch.amp.autocast(device_type='cuda' if DEVICE.type=='cuda' else 'cpu', enabled=(scaler is not None)):
            outputs = model(inputs)
            loss = mixup_criterion(criterion, outputs, ya.to(DEVICE), yb.to(DEVICE), lam) if USE_MIXUP else criterion(outputs, labels)
        if scaler is not None:
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
        else:
            loss.backward(); optimizer.step()
        running_loss += loss.item()
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item(); total += labels.size(0)
    return running_loss / len(loader), 100.0 * correct / total

def evaluate(model, loader, criterion):
    model.eval(); running_loss=0.0; total=0; correct=0; y_true=[]; y_pred=[]
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            outputs = model(inputs); loss = criterion(outputs, labels)
            running_loss += loss.item()
            preds = outputs.argmax(dim=1); correct += (preds == labels).sum().item(); total += labels.size(0)
            y_true.extend(labels.cpu().numpy()); y_pred.extend(preds.cpu().numpy())
    return running_loss/len(loader), 100.0*correct/total, \
           precision_score(y_true,y_pred,average='macro',zero_division=0), \
           recall_score(y_true,y_pred,average='macro',zero_division=0), \
           f1_score(y_true,y_pred,average='macro',zero_division=0)

def plot_and_save(epochs, tr_losses, val_losses, tr_accs, val_accs, out_dir:Path):
    plt.figure(figsize=(8,4)); plt.plot(epochs,tr_losses,label='Train Loss'); plt.plot(epochs,val_losses,label='Val Loss')
    plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.title('Loss Curves'); plt.legend(); plt.grid(True); plt.tight_layout()
    plt.savefig(out_dir/'loss_curve.png',dpi=150); plt.close()
    plt.figure(figsize=(8,4)); plt.plot(epochs,tr_accs,label='Train Acc'); plt.plot(epochs,val_accs,label='Val Acc')
    plt.xlabel('Epoch'); plt.ylabel('Accuracy (%)'); plt.title('Accuracy Curves'); plt.legend(); plt.grid(True); plt.tight_layout()
    plt.savefig(out_dir/'acc_curve.png',dpi=150); plt.close()
    fig,axs = plt.subplots(1,2,figsize=(12,4))
    axs[0].plot(epochs,tr_losses,label='Train Loss'); axs[0].plot(epochs,val_losses,label='Val Loss'); axs[0].legend(); axs[0].grid(True)
    axs[1].plot(epochs,tr_accs,label='Train Acc'); axs[1].plot(epochs,val_accs,label='Val Acc'); axs[1].legend(); axs[1].grid(True)
    plt.suptitle('Train/Val Metrics'); plt.tight_layout(rect=[0,0,1,0.95]); plt.savefig(out_dir/'acc_loss_combined.png',dpi=150); plt.close()

def run():
    seed_everything(SEED)
    train_loader, test_loader = get_loaders()
    model = ResNet18CIFAR().to(DEVICE)
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
    scaler = torch.amp.GradScaler(enabled=(DEVICE.type=='cuda'))

    best_acc=0.0
    log_csv = OUTPUT_ROOT/'log_sgd.csv'
    with open(log_csv,'w',newline='') as f:
        writer=csv.writer(f); writer.writerow(["epoch","train_loss","train_acc","val_loss","val_acc","prec","rec","f1","lr","time"])

    epochs=[]; tr_losses=[]; val_losses=[]; tr_accs=[]; val_accs=[]

    for epoch in range(1, NUM_EPOCHS+1):
        t0=time.time()
        tr_loss,tr_acc = train_one_epoch(model, train_loader, optimizer, criterion, scaler)
        val_loss,val_acc,prec,rec,f1 = evaluate(model, test_loader, criterion)
        lr = optimizer.param_groups[0]['lr']; scheduler.step()
        if val_acc > best_acc:
            best_acc = val_acc; torch.save(model.state_dict(), OUTPUT_ROOT/'best_resnet18_sgd.pth')
        with open(log_csv,'a',newline='') as f:
            writer=csv.writer(f)
            writer.writerow([epoch,f"{tr_loss:.4f}",f"{tr_acc:.2f}",f"{val_loss:.4f}",f"{val_acc:.2f}",
                             f"{prec:.4f}",f"{rec:.4f}",f"{f1:.4f}",f"{lr:.6g}",f"{time.time()-t0:.2f}"])
        epochs.append(epoch); tr_losses.append(tr_loss); val_losses.append(val_loss); tr_accs.append(tr_acc); val_accs.append(val_acc)
        # === print every epoch (changed) ===
        print(f"[SGD] Epoch {epoch}/{NUM_EPOCHS}  train_loss={tr_loss:.4f} train_acc={tr_acc:.2f}%  val_loss={val_loss:.4f} val_acc={val_acc:.2f}%  prec={prec:.4f} rec={rec:.4f} f1={f1:.4f}  lr={lr:.6g}  time={time.time()-t0:.2f}s")

    print("SGD best val acc:", best_acc)
    plot_and_save(epochs, tr_losses, val_losses, tr_accs, val_accs, OUTPUT_ROOT)

if __name__ == '__main__':
    try: mp.set_start_method('spawn', force=True)
    except RuntimeError: pass
    run()
