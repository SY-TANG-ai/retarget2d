import os

# Work around duplicated OpenMP runtimes in some Windows Anaconda environments.
# This must run before importing torch/numpy-dependent modules.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from dataset import get_dataloader
from common import config
from model import get_autoencoder
from functional.utils import cycle
from agent import get_training_agent
from functional.visualization import visulize_motion_in_training
import torch
from collections import OrderedDict, defaultdict
from tqdm import tqdm
from tensorboardX import SummaryWriter
import argparse
import time
from datetime import datetime

torch.backends.cudnn.benchmark = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-n', '--name', type=str, choices=['skeleton', 'view', 'full'],
                        default='full', help='training task structure (default: full)')
    parser.add_argument('--model-structure', choices=['cnn'], default='cnn',
                        help='network architecture (currently: cnn)')
    # parser.add_argument('-c', '--continue', dest='continue_path', type=str, required=False)
    parser.add_argument('-g', '--gpu_ids', type=int, default=0, required=False, help="specify gpu ids")
    parser.add_argument('--disable_triplet', action='store_true', default=False, help="disable triplet loss")
    parser.add_argument('--use_footvel_loss', action='store_true', default=False, help="use use footvel loss")
    parser.add_argument('--vis', action='store_true', default=False, help="visualize output in training")
    parser.add_argument('--epochs', type=int, default=None,
                        help="number of training epochs (default: config.nr_epochs)")
    parser.add_argument('--checkpoint_interval', type=int, default=None,
                        help="save a checkpoint every N epochs (default: config.save_frequency)")
    args = parser.parse_args()

    args.run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    config.initialize(args)
    print("Training task:", config.name)
    print("Model structure:", config.model_structure)
    print("Run ID:", config.run_id)
    print("Checkpoint directory:", config.model_dir)
    print("TensorBoard directory:", config.log_dir)

    if args.epochs is not None:
        config.nr_epochs = args.epochs
    if args.checkpoint_interval is not None:
        config.save_frequency = args.checkpoint_interval

    net = get_autoencoder(config)
    print(net)
    net = net.to(config.device)

    # create tensorboard writer
    train_tb = SummaryWriter(os.path.join(config.log_dir, 'train.events'))
    val_tb = SummaryWriter(os.path.join(config.log_dir, 'val.events'))

    # create dataloader
    train_loader = get_dataloader('train', config, config.batch_size, config.num_workers)
    mean_pose, std_pose = train_loader.dataset.mean_pose, train_loader.dataset.std_pose
    val_loader = get_dataloader('val', config, config.batch_size, config.num_workers)
    val_loader_cycle = cycle(val_loader)

    # create training agent
    tr_agent = get_training_agent(config, net)
    clock = tr_agent.clock

    # start training
    training_start_time = time.perf_counter()
    interval_start_time = training_start_time
    for e in range(config.nr_epochs):

        # accumulate epoch-level training loss for tensorboard
        epoch_loss_sums = defaultdict(float)
        epoch_loss_count = 0

        # begin iteration
        pbar = tqdm(train_loader)
        for b, data in enumerate(pbar):
            # train step
            outputs, losses = tr_agent.train_func(data)

            losses_values = {k:v.item() for k, v in losses.items()}

            # record loss to tensorboard
            for k, v in losses_values.items():
                train_tb.add_scalar(k, v, clock.step)
                epoch_loss_sums[k] += v * data['input1'].shape[0]
            epoch_loss_count += data['input1'].shape[0]

            # visualize
            if args.vis and clock.step % config.visualize_frequency == 0:
                imgs = visulize_motion_in_training(outputs, mean_pose, std_pose)
                for k, img in imgs.items():
                    train_tb.add_image(k, torch.from_numpy(img), clock.step)

            pbar.set_description("EPOCH[{}][{}/{}]".format(e, b, len(train_loader)))
            pbar.set_postfix(OrderedDict({"loss": sum(losses_values.values())}))

            # validation step
            if clock.step % config.val_frequency == 0:
                data = next(val_loader_cycle)

                outputs, losses = tr_agent.val_func(data)

                losses_values = {k: v.item() for k, v in losses.items()}

                for k, v in losses_values.items():
                    val_tb.add_scalar(k, v, clock.step)

                if args.vis and clock.step % config.visualize_frequency == 0:
                    imgs = visulize_motion_in_training(outputs, mean_pose, std_pose)
                    for k, img in imgs.items():
                        val_tb.add_image(k, torch.from_numpy(img), clock.step)

            clock.tick()

        train_tb.add_scalar('learning_rate', tr_agent.optimizer.param_groups[-1]['lr'], clock.epoch)
        tr_agent.update_learning_rate()

        if clock.epoch % config.save_frequency == 0:
            tr_agent.save_network()
        tr_agent.save_network('latest.pth.tar')

        clock.tock()

        epoch_number = e + 1
        epoch_time = time.perf_counter() - interval_start_time
        train_tb.add_scalar('epoch_time_seconds', epoch_time, epoch_number)
        interval_start_time = time.perf_counter()

        # epoch-level average training loss
        for k, total in epoch_loss_sums.items():
            train_tb.add_scalar('epoch/' + k, total / epoch_loss_count, epoch_number)

        # full validation pass over the whole val split, once per epoch
        val_loss_sums = defaultdict(float)
        val_loss_count = 0
        for val_data in val_loader:
            _, val_losses = tr_agent.val_func(val_data)
            batch_size = val_data['input1'].shape[0]
            for k, v in val_losses.items():
                val_loss_sums[k] += float(v.item()) * batch_size
            val_loss_count += batch_size
        for k, total in val_loss_sums.items():
            val_tb.add_scalar('epoch/' + k, total / val_loss_count, epoch_number)

        if epoch_number % 10 == 0:
            elapsed_time = time.perf_counter() - training_start_time
            average_time = elapsed_time / epoch_number
            print(
                "Epoch [{}/{}] time: {:.2f}s, elapsed: {:.2f}s, "
                "average: {:.2f}s/epoch".format(
                    epoch_number, config.nr_epochs,
                    epoch_time, elapsed_time, average_time
                )
            )

    train_tb.flush()
    val_tb.flush()
    train_tb.close()
    val_tb.close()


if __name__ == '__main__':
    main()
