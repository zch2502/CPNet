"""
Efficiency measurement: parameter count, MACs, inference latency and peak memory.

A real batch of ETTh1 is used, so the measured tensors have exactly the shape
they have during training. Requires `thop` and `psutil`.

Usage (from the repository root, with ./dataset/ populated):
    python -u scripts/measure/measure.py --model CPNet --model_type mlp
"""

import argparse
import importlib
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import psutil  # noqa: E402
import torch  # noqa: E402

try:  # thop is only needed for the MACs measurement
    from thop import profile  # noqa: E402
except ImportError:  # pragma: no cover
    profile = None

from data_provider.data_factory import data_provider  # noqa: E402
from utils.cycle_detection import ACFCycleDetector  # noqa: E402

# models that take the cycle phase index as a second forward argument
CYCLE_MODELS = {'CycleNet', 'TQNet', 'CPNet', 'CycleiTransformer'}


def load_model_class(model_name):
    """Import models.<model_name> and return its Model class (None if missing)."""
    try:
        module = importlib.import_module('models.{}'.format(model_name))
        return getattr(module, 'Model', None)
    except ImportError:
        print('warning: models.{} does not exist, skipping'.format(model_name))
        return None
    except Exception as exc:  # noqa: BLE001
        print('warning: importing models.{} failed: {}'.format(model_name, exc))
        return None


class Args:
    """Configuration object covering every attribute used by the model classes."""

    def __init__(self, seq_len=96, pred_len=96, enc_in=7, cycle=24,
                 model_type='mlp', d_model=512, use_revin=True,
                 fc_dropout=0.1, head_dropout=0.0):
        # architecture
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.label_len = 0
        self.enc_in = enc_in
        self.dec_in = enc_in
        self.c_out = enc_in
        self.individual = 0
        self.use_revin = use_revin
        self.revin = 1 if use_revin else 0
        self.cycle = cycle
        self.cycle_len = cycle
        self.model_type = model_type
        self.d_model = d_model
        self.n_heads = 8
        self.e_layers = 3
        self.d_layers = 1
        self.d_ff = 2048
        self.factor = 1
        self.moving_avg = 25
        self.padding = 0
        self.distil = True
        self.dropout = 0.1
        self.fc_dropout = fc_dropout
        self.head_dropout = head_dropout
        self.embed = 'timeF'
        self.embed_type = 0
        self.freq = 'h'
        self.activation = 'gelu'
        self.output_attention = False
        self.patch_len = 16
        self.stride = 8
        self.padding_patch = 'end'
        self.affine = 0
        self.subtract_last = 0
        self.decomposition = 0
        self.kernel_size = 25
        self.num_kernels = 3

        # data loading
        self.data = 'ETTh1'
        self.root_path = './dataset/'
        self.data_path = 'ETTh1.csv'
        self.features = 'M'
        self.target = 'OT'
        self.batch_size = 32
        self.num_workers = 0


def load_batch(data_args, device):
    """Load the first ETTh1 training batch and the training series itself."""
    data_set, data_loader = data_provider(data_args, flag='train')
    for batch_x, _, _, _, batch_cycle in data_loader:
        return data_set.data_x, batch_x.float().to(device), batch_cycle.int().to(device)
    raise RuntimeError('could not load a batch from the training split')


def measure(model_name, seq_len, pred_len, enc_in, cycle, model_type, d_model,
            use_revin, fc_dropout, head_dropout,
            root_path='./dataset/', data_path='ETTh1.csv'):
    header = '{} (enc_in={}, seq_len={}, pred_len={}, cycle={})'.format(
        model_name, enc_in, seq_len, pred_len, cycle)
    print('\n' + '=' * 60)
    print('measuring: ' + header)
    print('=' * 60)

    ModelClass = load_model_class(model_name)
    if ModelClass is None:
        return None

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    args = Args(seq_len, pred_len, enc_in, cycle, model_type, d_model, use_revin,
                fc_dropout, head_dropout)
    args.root_path = root_path
    args.data_path = data_path

    # the cycle length must be known before the model is built
    train_series, batch_x, batch_cycle = load_batch(args, device)
    if model_name in CYCLE_MODELS and (cycle is None or cycle <= 0):
        cycle = ACFCycleDetector().detect(train_series)
        args.cycle = cycle
        args.cycle_len = cycle
        print('[CycleDetector] ACF on the training split -> T={}'.format(cycle))

    try:
        model = ModelClass(args).to(device)
    except Exception as exc:  # noqa: BLE001
        print('error: could not instantiate {}: {}'.format(model_name, exc))
        return None
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    print('1. parameters: {:,} ({:.1f} K)'.format(total_params, total_params / 1000))
    print('   real ETTh1 batch: {}'.format(tuple(batch_x.shape)))

    needs_cycle = model_name in CYCLE_MODELS
    x = batch_x[0:1, :, :]                      # (1, seq_len, enc_in)
    inputs = (x, batch_cycle[0:1]) if needs_cycle else (x,)

    macs = None
    try:
        if profile is None:
            raise ImportError('thop is not installed, run: pip install thop')
        flops, _ = profile(model, inputs=inputs, verbose=False)
        macs = flops / 1e6
        print('2. MACs: {:.2f} M'.format(macs))
    except Exception as exc:  # noqa: BLE001
        print('2. MACs: failed ({})'.format(exc))

    infer_time = None
    try:
        with torch.no_grad():
            for _ in range(10):
                _ = model(*inputs)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(100):
                _ = model(*inputs)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            infer_time = (time.perf_counter() - start) / 100 * 1000
        print('3. inference latency (batch=1): {:.2f} ms'.format(infer_time))
    except Exception as exc:  # noqa: BLE001
        print('3. inference latency: failed ({})'.format(exc))

    mem = None
    try:
        model.train()
        cycle_batch = batch_cycle
        pred = model(batch_x, cycle_batch) if needs_cycle else model(batch_x)
        if isinstance(pred, tuple):
            pred = pred[0]
        loss = torch.nn.MSELoss()(pred, torch.randn_like(pred))
        loss.backward()
        if device.type == 'cuda':
            mem = torch.cuda.max_memory_allocated() / 1024 ** 2
        else:
            mem = psutil.virtual_memory().used / 1024 ** 2
        print('4. peak training memory (batch={}): {:.1f} MB'.format(batch_x.shape[0], mem))
    except Exception as exc:  # noqa: BLE001
        print('4. peak training memory: failed ({})'.format(exc))
        mem = None

    return {
        'model': model_name,
        'params_k': total_params / 1000,
        'macs_m': macs,
        'infer_ms': infer_time,
        'mem_mb': mem,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, required=True, help='model name, e.g. CPNet or DLinear')
    parser.add_argument('--enc_in', type=int, default=7, help='number of input channels (ETTh1=7)')
    parser.add_argument('--seq_len', type=int, default=96, help='lookback window')
    parser.add_argument('--pred_len', type=int, default=96, help='prediction horizon')
    parser.add_argument('--cycle', type=int, default=0,
                        help='cycle length; 0 = detect it with the ACF module')
    parser.add_argument('--model_type', type=str, default='mlp', help='CPNet backbone type')
    parser.add_argument('--d_model', type=int, default=512, help='hidden dimension')
    parser.add_argument('--use_revin', action='store_true', default=True, help='use instance normalisation')
    parser.add_argument('--fc_dropout', type=float, default=0.1, help='PatchTST dropout')
    parser.add_argument('--head_dropout', type=float, default=0.0, help='PatchTST head dropout')
    parser.add_argument('--root_path', type=str, default='./dataset/', help='folder holding the csv files')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='csv used for the real batch')
    args = parser.parse_args()

    result = measure(args.model, args.seq_len, args.pred_len, args.enc_in,
                     args.cycle, args.model_type, args.d_model, args.use_revin,
                     args.fc_dropout, args.head_dropout,
                     root_path=args.root_path, data_path=args.data_path)

    if result is None:
        print('measurement failed.')
        return

    print('\n' + '=' * 60)
    print('result')
    print('=' * 60)
    print('{:<12} | Params: {:>8.1f} K | MACs: {:>8} M | Infer: {:>8} ms | Mem: {:>8} MB'.format(
        result['model'],
        result['params_k'],
        'N/A' if result['macs_m'] is None else '{:.2f}'.format(result['macs_m']),
        'N/A' if result['infer_ms'] is None else '{:.2f}'.format(result['infer_ms']),
        'N/A' if result['mem_mb'] is None else '{:.1f}'.format(result['mem_mb']),
    ))


if __name__ == '__main__':
    main()
