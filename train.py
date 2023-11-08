import json

from utils.data import BlimpResponseDataset, Normalizer, remove_roll_moment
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
from utils.code_snippets import extract_keys,has_key


# Settings:
PRINT_UPDATES = False
UPDRAFT_PROPERTIES = ("blimp_lin_vy", "blimp_roll")


def parse_args():
    parser = argparse.ArgumentParser(description="Tool to train a TCN-based updraft estimator")
    parser.add_argument("config",
                        help="File path to a YAML file containing the config")
    parser.add_argument("--dataset_dir", default=None,
                        help="Directory where the dataset is stored, default: Use directory specified in config")
    parser.add_argument("--train_folder", default="train",
                        help="Name of the folder in dataset_dir that contains the training data, default: 'train'")
    parser.add_argument("--val_folder", default="val",
                        help="Name of the folder in dataset_dir that contains the validation data, default: 'val'")
    parser.add_argument("--x_folder", default="x",
                        help="Name of the folders in dataset_dir/... that contain the features, default: 'x'")
    parser.add_argument("--y_folder", default="y",
                        help="Name of the folders in dataset_dir/... that contain the labels, default: 'y'")
    parser.add_argument("--checkpoints_folder", default="checkpoints",
                        help="Name of the folder where the checkpoints will be saved, default: 'checkpoints'")
    parser.add_argument("--loss_data_folder", default="loss_data",
                        help="Name of the folder where the loss data will be saved, default: 'loss_data'")
    parser.add_argument("--models_folder", default="models",
                        help="Name of the folder where the models will be saved, default: 'models'")
    parser.add_argument("--device", default=None,
                        help="Device used for training, default: use GPU if available")
    return parser.parse_args()


def train_loop(dataloader, model, loss_fn, optimizer, device, config,return_example=False, gradient_clip=False, weight_offset=None):
    size = len(dataloader.dataset)
    model.train()
    loss_train = 0
    for batch, (x, y) in enumerate(dataloader):
        # Move data to device
        x, y = x.float().to(device), y.float().to(device)


        # Compute prediction and loss
        pred = model(x)
        # print("pred =",pred)
        if weight_offset is None:
            loss = loss_fn(pred, y)
        else:
            d_label_columns = []
            abc_label_columns = []
            abc_pred_columns = []
            d_pred_columns = []
            output_idx = 0
            obs_idx = 0
            if has_key(config["normalization"]["labels_and_predictions_range"],"a_x"): 
                abc_label_columns += [obs_idx]
                abc_pred_columns += [output_idx]
                obs_idx += 1
                output_idx += 1
            # columns_to_unnorm = np.array((0,1,2,3,4,5,6,7,8,9,10,11))
            if has_key(config["normalization"]["labels_and_predictions_range"],"b_x"): 
                abc_label_columns += [obs_idx]
                abc_pred_columns += [output_idx]
                obs_idx += 1
                output_idx += 1
            if has_key(config["normalization"]["labels_and_predictions_range"],"c_x"): 
                abc_label_columns += [obs_idx]
                abc_pred_columns += [output_idx]
                obs_idx += 1
                output_idx += 1             
            if has_key(config["normalization"]["labels_and_predictions_range"],"d_x"): 
                d_label_columns += [obs_idx]
                d_pred_columns += [output_idx]
                output_idx += 1  
                obs_idx += 1
            if has_key(config["normalization"]["labels_and_predictions_range"],"a_y"): 
                abc_label_columns += [obs_idx]
                abc_pred_columns += [output_idx]
                obs_idx += 1
                output_idx += 1  
            if has_key(config["normalization"]["labels_and_predictions_range"],"b_y"): 
                abc_label_columns += [obs_idx]
                abc_pred_columns += [output_idx]
                obs_idx += 1
                output_idx += 1  
            if has_key(config["normalization"]["labels_and_predictions_range"],"c_y"): 
                abc_label_columns += [obs_idx]
                abc_pred_columns += [output_idx]
                obs_idx += 1
                output_idx += 1               
            if has_key(config["normalization"]["labels_and_predictions_range"],"d_y"): 
                d_label_columns += [obs_idx]
                d_pred_columns += [output_idx]
                output_idx += 1  
                obs_idx += 1  
            if has_key(config["normalization"]["labels_and_predictions_range"],"a_z"): 
                abc_label_columns += [obs_idx]
                abc_pred_columns += [output_idx]
                obs_idx += 1
                output_idx += 1  
            if has_key(config["normalization"]["labels_and_predictions_range"],"b_z"): 
                abc_label_columns += [obs_idx]
                abc_pred_columns += [output_idx]
                obs_idx += 1
                output_idx += 1  
            if has_key(config["normalization"]["labels_and_predictions_range"],"c_z"): 
                abc_label_columns += [obs_idx]
                abc_pred_columns += [output_idx]
                obs_idx += 1
                output_idx += 1            
            if has_key(config["normalization"]["labels_and_predictions_range"],"d_z"): 
                d_label_columns += [obs_idx]
                d_pred_columns += [output_idx]
                output_idx += 1  
                obs_idx += 1
            if has_key(config["normalization"]["labels_and_predictions_range"],"a_roll"): 
                abc_label_columns += [obs_idx]
                abc_pred_columns += [output_idx]
                obs_idx += 1
                output_idx += 1  
            if has_key(config["normalization"]["labels_and_predictions_range"],"b_roll"): 
                abc_label_columns += [obs_idx]
                abc_pred_columns += [output_idx]
                obs_idx += 1
                output_idx += 1  
            if has_key(config["normalization"]["labels_and_predictions_range"],"c_roll"): 
                abc_label_columns += [obs_idx]
                abc_pred_columns += [output_idx]
                output_idx += 1            
            if has_key(config["normalization"]["labels_and_predictions_range"],"d_roll"): 
                d_label_columns += [obs_idx]
                d_pred_columns += [output_idx]
                output_idx += 1  
                obs_idx += 1    
            if has_key(config["normalization"]["labels_and_predictions_range"],"a_pitch"): 
                abc_label_columns += [obs_idx]
                abc_pred_columns += [output_idx]
                obs_idx += 1
                output_idx += 1  
            if has_key(config["normalization"]["labels_and_predictions_range"],"b_pitch"): 
                abc_label_columns += [obs_idx]
                abc_pred_columns += [output_idx]
                obs_idx += 1
                output_idx += 1  
            if has_key(config["normalization"]["labels_and_predictions_range"],"c_pitch"): 
                abc_label_columns += [obs_idx]
                abc_pred_columns += [output_idx]
                obs_idx += 1
                output_idx += 1             
            if has_key(config["normalization"]["labels_and_predictions_range"],"d_pitch"): 
                d_label_columns += [obs_idx]
                d_pred_columns += [output_idx]
                output_idx += 1  
                obs_idx += 1     
            if has_key(config["normalization"]["labels_and_predictions_range"],"a_yaw"): 
                abc_label_columns += [obs_idx]
                abc_pred_columns += [output_idx]
                obs_idx += 1
                output_idx += 1  
            if has_key(config["normalization"]["labels_and_predictions_range"],"b_yaw"): 
                abc_label_columns += [obs_idx]
                abc_pred_columns += [output_idx]
                obs_idx += 1
                output_idx += 1  
            if has_key(config["normalization"]["labels_and_predictions_range"],"c_yaw"): 
                abc_label_columns += [obs_idx]
                abc_pred_columns += [output_idx]
                obs_idx += 1
                output_idx += 1                
            if has_key(config["normalization"]["labels_and_predictions_range"],"d_yaw"): 
                d_label_columns += [obs_idx]
                d_pred_columns += [output_idx]
                output_idx += 1  
                obs_idx += 1
            d_label_columns = tuple(d_label_columns)
            abc_label_columns = tuple(abc_label_columns)
            abc_pred_columns = tuple(abc_pred_columns)
            d_pred_columns = tuple(d_pred_columns)
            loss = weight_offset * loss_fn(pred[:,d_pred_columns], y[:,d_label_columns]) + (1-weight_offset) * loss_fn(pred[:, abc_pred_columns], y[:, abc_label_columns])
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


def val_loop(dataloader, model, loss_fn, device, config, return_example=False, return_data=False, weight_offset=None):
    model.eval()
    size = len(dataloader.dataset)
    loss_val = 0

    if return_data:
        preds = None
        labels = None
    with torch.no_grad():
        for x, y in dataloader:
            
            # Move data to device
            x, y = x.float().to(device), y.float().to(device)

            # Compute prediction and loss
            pred = model(x)
            if weight_offset is None:
                loss = loss_fn(pred, y)
            else:
                d_label_columns = []
                abc_label_columns = []
                abc_pred_columns = []
                d_pred_columns = []
                output_idx = 0
                obs_idx = 0
                if has_key(config["normalization"]["labels_and_predictions_range"],"a_x"): 
                    abc_label_columns += [obs_idx]
                    abc_pred_columns += [output_idx]
                    obs_idx += 1
                    output_idx += 1
                # columns_to_unnorm = np.array((0,1,2,3,4,5,6,7,8,9,10,11))
                if has_key(config["normalization"]["labels_and_predictions_range"],"b_x"): 
                    abc_label_columns += [obs_idx]
                    abc_pred_columns += [output_idx]
                    obs_idx += 1
                    output_idx += 1
                if has_key(config["normalization"]["labels_and_predictions_range"],"c_x"): 
                    abc_label_columns += [obs_idx]
                    abc_pred_columns += [output_idx]
                    obs_idx += 1
                    output_idx += 1             
                if has_key(config["normalization"]["labels_and_predictions_range"],"d_x"): 
                    d_label_columns += [obs_idx]
                    d_pred_columns += [output_idx]
                    output_idx += 1  
                    obs_idx += 1
                if has_key(config["normalization"]["labels_and_predictions_range"],"a_y"): 
                    abc_label_columns += [obs_idx]
                    abc_pred_columns += [output_idx]
                    obs_idx += 1
                    output_idx += 1  
                if has_key(config["normalization"]["labels_and_predictions_range"],"b_y"): 
                    abc_label_columns += [obs_idx]
                    abc_pred_columns += [output_idx]
                    obs_idx += 1
                    output_idx += 1  
                if has_key(config["normalization"]["labels_and_predictions_range"],"c_y"): 
                    abc_label_columns += [obs_idx]
                    abc_pred_columns += [output_idx]
                    obs_idx += 1
                    output_idx += 1               
                if has_key(config["normalization"]["labels_and_predictions_range"],"d_y"): 
                    d_label_columns += [obs_idx]
                    d_pred_columns += [output_idx]
                    output_idx += 1  
                    obs_idx += 1  
                if has_key(config["normalization"]["labels_and_predictions_range"],"a_z"): 
                    abc_label_columns += [obs_idx]
                    abc_pred_columns += [output_idx]
                    obs_idx += 1
                    output_idx += 1  
                if has_key(config["normalization"]["labels_and_predictions_range"],"b_z"): 
                    abc_label_columns += [obs_idx]
                    abc_pred_columns += [output_idx]
                    obs_idx += 1
                    output_idx += 1  
                if has_key(config["normalization"]["labels_and_predictions_range"],"c_z"): 
                    abc_label_columns += [obs_idx]
                    abc_pred_columns += [output_idx]
                    obs_idx += 1
                    output_idx += 1            
                if has_key(config["normalization"]["labels_and_predictions_range"],"d_z"): 
                    d_label_columns += [obs_idx]
                    d_pred_columns += [output_idx]
                    output_idx += 1  
                    obs_idx += 1
                if has_key(config["normalization"]["labels_and_predictions_range"],"a_roll"): 
                    abc_label_columns += [obs_idx]
                    abc_pred_columns += [output_idx]
                    obs_idx += 1
                    output_idx += 1  
                if has_key(config["normalization"]["labels_and_predictions_range"],"b_roll"): 
                    abc_label_columns += [obs_idx]
                    abc_pred_columns += [output_idx]
                    obs_idx += 1
                    output_idx += 1  
                if has_key(config["normalization"]["labels_and_predictions_range"],"c_roll"): 
                    abc_label_columns += [obs_idx]
                    abc_pred_columns += [output_idx]
                    output_idx += 1            
                if has_key(config["normalization"]["labels_and_predictions_range"],"d_roll"): 
                    d_label_columns += [obs_idx]
                    d_pred_columns += [output_idx]
                    output_idx += 1  
                    obs_idx += 1    
                if has_key(config["normalization"]["labels_and_predictions_range"],"a_pitch"): 
                    abc_label_columns += [obs_idx]
                    abc_pred_columns += [output_idx]
                    obs_idx += 1
                    output_idx += 1  
                if has_key(config["normalization"]["labels_and_predictions_range"],"b_pitch"): 
                    abc_label_columns += [obs_idx]
                    abc_pred_columns += [output_idx]
                    obs_idx += 1
                    output_idx += 1  
                if has_key(config["normalization"]["labels_and_predictions_range"],"c_pitch"): 
                    abc_label_columns += [obs_idx]
                    abc_pred_columns += [output_idx]
                    obs_idx += 1
                    output_idx += 1             
                if has_key(config["normalization"]["labels_and_predictions_range"],"d_pitch"): 
                    d_label_columns += [obs_idx]
                    d_pred_columns += [output_idx]
                    output_idx += 1  
                    obs_idx += 1     
                if has_key(config["normalization"]["labels_and_predictions_range"],"a_yaw"): 
                    abc_label_columns += [obs_idx]
                    abc_pred_columns += [output_idx]
                    obs_idx += 1
                    output_idx += 1  
                if has_key(config["normalization"]["labels_and_predictions_range"],"b_yaw"): 
                    abc_label_columns += [obs_idx]
                    abc_pred_columns += [output_idx]
                    obs_idx += 1
                    output_idx += 1  
                if has_key(config["normalization"]["labels_and_predictions_range"],"c_yaw"): 
                    abc_label_columns += [obs_idx]
                    abc_pred_columns += [output_idx]
                    obs_idx += 1
                    output_idx += 1                
                if has_key(config["normalization"]["labels_and_predictions_range"],"d_yaw"): 
                    d_label_columns += [obs_idx]
                    d_pred_columns += [output_idx]
                    output_idx += 1  
                    obs_idx += 1
                d_label_columns = tuple(d_label_columns)
                abc_label_columns = tuple(abc_label_columns)
                abc_pred_columns = tuple(abc_pred_columns)
                d_pred_columns = tuple(d_pred_columns)
                loss = weight_offset * loss_fn(pred[:, d_pred_columns], y[:, d_label_columns]) + (
                            1 - weight_offset) * loss_fn(pred[:, abc_pred_columns], y[:, abc_label_columns])
            loss_val += loss * len(x)

            # Compute detailed loss
            if return_data:
                if preds is None:
                    preds = pred
                    labels = y
                else:
                    preds = torch.cat((preds, pred), 0)
                    labels = torch.cat((labels, y), 0)
    loss_val /= size

    output = (loss_val, )
    if return_example:
        output += (pred[0], y[0])
    if return_data:
        output += (preds, labels)
    return output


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
    if config["training"]["use_roll_moment_data"]:
        x_transform_functions = (normalizer.normalize_x, np.transpose)
    else:
        x_transform_functions = (normalizer.normalize_x, remove_roll_moment, np.transpose)
    dataset_dir = args.dataset_dir if args.dataset_dir is not None else config["training"]["dataset_dir"]
    data_train = BlimpResponseDataset(os.path.join(dataset_dir, args.train_folder, args.x_folder),
                                 os.path.join(dataset_dir, args.train_folder, args.y_folder),
                                 config,
                                 x_transform_functions, 
                                 normalizer.normalize_y)
    data_val = BlimpResponseDataset(os.path.join(dataset_dir, args.val_folder, args.x_folder),
                               os.path.join(dataset_dir, args.val_folder, args.y_folder),
                               config,
                               x_transform_functions, 
                               normalizer.normalize_y)

    # Configure dataloader
    dataloader_train = DataLoader(data_train, batch_size=config["training"]["mini_batch_size"], shuffle=True)
    dataloader_val = DataLoader(data_val, batch_size=config["training"]["mini_batch_size"], shuffle=True)

    # Configure network
    model = TCN(config).to(device)

    # Define loss function
    if config["training"]["loss_fn"] == "ordered":
        loss_fn = nn.MSELoss()
    else:
        raise RuntimeError("Invalid config for loss function selection.")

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
    loss_list = {"train": [], "val": []}
    for epoch in tqdm(range(config["training"]["epochs"])):
        if PRINT_UPDATES:
            print(f"\nEpoch {epoch + 1}\n-------------------------------")
        loss_train, example_pred_train, example_label_train = train_loop(dataloader_train, model, loss_fn, optimizer,
                                                                         device, config,return_example=True,
                                                                         gradient_clip=config["training"]["gradient_clipping"],
                                                                         weight_offset=config["training"]["weight_offset"])
        loss_val, example_pred_val, example_label_val, preds, labels = val_loop(dataloader_val, model, loss_fn,
                                                                              device, config, return_example=True, return_data=True,
                                                                                weight_offset=config["training"]["weight_offset"])

        loss_list["train"].append(loss_train.item())
        loss_list["val"].append(loss_val.item())
        preds, labels = preds.cpu().numpy(), labels.cpu().numpy()
        # mse_per_updraft = calc_mse_per_updraft(preds, labels, normalizer, config["updrafts"]["n"][1])
        # mae_per_property = calc_mae_per_property(preds, labels, normalizer)

        # Send info to TensorBoard
        writer.add_scalar(f"Loss/train", loss_train, epoch)
        writer.add_scalar(f"Loss/val", loss_val, epoch)
        writer.add_scalar(f"LR", lr_scheduler.get_last_lr()[0], epoch)
        # for i in range(1, config["updrafts"]["n"][1]+1, 1):
        #     for k in range(1, config["updrafts"]["n"][1]+1, 1):
        #         if mse_per_updraft[i][k] == 0:
        #             continue
        #         else:
        #             writer.add_scalar(f"MSE (val, {k} updraft(s)/updraft {i}", mse_per_updraft[i][k], epoch)
        # for i, p in enumerate(UPDRAFT_PROPERTIES):
        #     writer.add_scalar(f"MAE per Property (val, 1st updraft)/{p}", mae_per_property[i], epoch)
        writer.add_text(f"Examples/train",
                        f"True: {example_label_train}  \n Pred: {example_pred_train}", epoch)
        writer.add_text(f"Examples/val",
                        f"True: {example_label_val}  \n Pred: {example_pred_val}", epoch)

        # TODO: Add RMSE for unnormalized predictions of individual properties, first, second, and third updraft

        # Save checkpoint
        torch.save({'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': lr_scheduler.state_dict(),
                    'loss': loss_train},
                   f"{args.checkpoints_folder}/latest_checkpoint_{config['training']['experiment_name']}.pth")

        # Save loss file
        with open(os.path.join(args.loss_data_folder, f"loss_{config['training']['experiment_name']}.json"),
                  "w") as f:
            json.dump(loss_list, f)

        lr_scheduler.step()

    # Close TensorBoard writer
    writer.flush()
    writer.close()

    # Save model
    torch.save(model.state_dict(), f"{args.models_folder}/model_{config['training']['experiment_name']}.pth")

    # Save loss file
    with open(os.path.join(args.loss_data_folder, f"loss_{config['training']['experiment_name']}.json"), "w") as f:
        json.dump(loss_list, f)

    print("Training completed.")


if __name__ == '__main__':
    args = parse_args()
    main(args)
