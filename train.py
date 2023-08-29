from utils.data import UpdraftsDataset, Normalizer
from utils.training import ArbitraryOrderMSE
from networks.tcn import TCN
import numpy as np
import yaml
import os
import argparse
import torch
import torch.nn as nn
from tqdm import tqdm
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

# Settings:
PRINT_UPDATES = False


def parse_args():
    parser = argparse.ArgumentParser(description="Tool to train a TCN-based updraft estimator")
    parser.add_argument("config",
                        help="File path to a YAML file containing the config")
    parser.add_argument("dataset_dir",
                        help="Directory where the dataset is stored")
    parser.add_argument("--train_folder", default="train",
                        help="Name of the folder in dataset_dir that contains the training data, default: 'train'")
    parser.add_argument("--val_folder", default="val",
                        help="Name of the folder in dataset_dir that contains the validation data, default: 'val'")
    parser.add_argument("--x_folder", default="x",
                        help="Name of the folders in dataset_dir/... that contain the features, default: 'x'")
    parser.add_argument("--y_folder", default="y",
                        help="Name of the folders in dataset_dir/... that contain the labels, default: 'y'")
    parser.add_argument("--checkpoints_folder", default="checkpoints",
                        help="Name of the folders where the checkpoints will be saved, default: 'checkpoints'")
    parser.add_argument("--models_folder", default="models",
                        help="Name of the folders where the models will be saved, default: 'models'")
    parser.add_argument("--device", default=None,
                        help="Device used for training, default: use GPU if available")
    return parser.parse_args()


def train_loop(dataloader, model, loss_fn, optimizer, device, return_example=False, gradient_clip=False):
    size = len(dataloader.dataset)
    model.train()
    loss_train = 0
    for batch, (x, y) in enumerate(dataloader):
        # Move data to device
        x, y = x.float().to(device), y.float().to(device)

        # Compute prediction and loss
        pred = model(x)
        loss = loss_fn(pred, y)
        loss_train += loss * len(x)

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        if gradient_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
        optimizer.step()

        if batch % 100 == 0 and PRINT_UPDATES:
            loss, current = loss.item(), (batch + 1) * len(x)
            print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")

    loss_train /= size

    if return_example:
        return loss_train, pred[0], y[0]
    else:
        return loss_train


def val_loop(dataloader, model, loss_fn, device, return_example=False):
    model.eval()
    size = len(dataloader.dataset)
    loss_val = 0
    with torch.no_grad():
        for x, y in dataloader:
            # Move data to device
            x, y = x.float().to(device), y.float().to(device)

            # Compute prediction and loss
            pred = model(x)
            loss = loss_fn(pred, y)
            loss_val += loss * len(x)

    loss_val /= size

    if return_example:
        return loss_val, pred[0], y[0]
    else:
        return loss_val


def main(args):
    # Set device for PyTorch
    if args.device:
        device = args.device
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")  # Use GPU if available

    # Load config
    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Set writer for TensorBoard
    writer = SummaryWriter(os.path.join(os.getcwd(), os.path.join("runs", f"{config['training']['experiment_name']}")))

    # Init data normalization
    normalizer = Normalizer(config)

    # Configure dataset
    data_train = UpdraftsDataset(os.path.join(args.dataset_dir, args.train_folder, args.x_folder),
                                 os.path.join(args.dataset_dir, args.train_folder, args.y_folder),
                                 (normalizer.normalize_x, np.transpose), normalizer.normalize_y)
    data_val = UpdraftsDataset(os.path.join(args.dataset_dir, args.val_folder, args.x_folder),
                               os.path.join(args.dataset_dir, args.val_folder, args.y_folder),
                               (normalizer.normalize_x, np.transpose), normalizer.normalize_y)

    # Configure dataloader
    dataloader_train = DataLoader(data_train, batch_size=config["training"]["mini_batch_size"], shuffle=True)
    dataloader_val = DataLoader(data_val, batch_size=config["training"]["mini_batch_size"], shuffle=True)

    # Configure network
    model = TCN(config).to(device)

    # Define loss function
    if config["training"]["loss_fn"] == "ordered":
        loss_fn = nn.MSELoss()
    elif config["training"]["loss_fn"] == "arbitrary_order":
        loss_fn = ArbitraryOrderMSE(config["updrafts"]["n"][1])
    else:
        raise RuntimeError("Invalid config for loss function selection.")

    #  Use loss function like loss=MSE(pred-y_1)*MSE(pred-y_2)*MSE(pred-y_3), where y_1 to y_3 are the different
    #  correct labels that only vary in the order of the updrafts. If one multiplicand becomes zero, the others can be
    #  large and it does not matter. Then I do not need the ordering in the labels anymore. Then only show the example
    #  where the true value is the one that leads to the smallest MSE.

    # Set optimizer settings
    if config["training"]["optimizer"] == "adam":
        optimizer = torch.optim.Adam(model.parameters(),
                                     lr=config["training"]["lr"],
                                     weight_decay=config["training"]["weight_decay"])
    elif config["training"]["optimizer"] == "sgd":
        optimizer = torch.optim.SGD(model.parameters(),
                                    lr=config["training"]["lr"],
                                    weight_decay=config["training"]["weight_decay"],
                                    momentum=config["training"]["momentum"],
                                    nesterov=True)
    else:
        raise RuntimeError("Invalid config for optimizer selection.")

    lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, config["training"]["lr_decay_steps"], gamma=0.1)

    # Train and validate
    print("Training started. Progress:")
    for epoch in tqdm(range(config["training"]["epochs"])):
        if PRINT_UPDATES:
            print(f"\nEpoch {epoch + 1}\n-------------------------------")
        loss_train, example_pred_train, example_label_train = train_loop(dataloader_train, model, loss_fn, optimizer,
                                                                         device, return_example=True,
                                                                         gradient_clip=config["training"]["gradient_clipping"])
        loss_val, example_pred_val, example_label_val = val_loop(dataloader_val, model, loss_fn,
                                                                 device, return_example=True)

        # Send info to TensorBoard
        writer.add_scalar(f"Loss/train", loss_train, epoch)
        writer.add_scalar(f"Loss/val", loss_val, epoch)
        writer.add_scalar(f"LR", lr_scheduler.get_last_lr()[0], epoch)
        writer.add_text(f"Examples/train",
                        f"True: {example_label_train}  \n Pred: {example_pred_train}", epoch)
        writer.add_text(f"Examples/val",
                        f"True: {example_label_val}  \n Pred: {example_pred_val}", epoch)

        # Save checkpoint
        if epoch % 5 == 0:
            torch.save({'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'scheduler_state_dict': lr_scheduler.state_dict(),
                        'loss': loss_train},
                       f"{args.checkpoints_folder}/latest_checkpoint_{config['training']['experiment_name']}.pth")

        lr_scheduler.step()

    # Close TensorBoard writer
    writer.flush()
    writer.close()

    # Save model
    torch.save(model.state_dict(), f"{args.models_folder}/model_{config['training']['experiment_name']}.pth")

    print("Training completed.")


if __name__ == '__main__':
    args = parse_args()
    main(args)
