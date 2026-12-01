import datetime
import json
import os
import time
import warnings

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.optim import lr_scheduler

from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from layers.Seq2Peak import Seq2Peak
from models import Informer, Autoformer, Transformer, DLinear, Linear, NLinear, PatchTST, SegRNN, CycleNet, \
    LDLinear, SparseTSF, RLinear, RMLP, CycleiTransformer, TQNet, CPNet
from utils.cycle_detection import resolve_cycle_length
from utils.metrics import metric
from utils.tools import EarlyStopping, adjust_learning_rate, visual, test_params_flop

warnings.filterwarnings('ignore')


class Exp_Main(Exp_Basic):
    """Training / validation / test loop shared by CPNet and all baselines.

    The peak-aware part of CPNet is implemented here as well: the Seq2Peak
    decoder turns a sequence prediction into cycle-level maxima and the peak-aware
    hybrid loss weights the sequence term and the peak term by alpha.
    """

    # models whose forward signature is forward(x, cycle_index)
    CYCLE_MODELS = ('Cycle', 'TQNet', 'CPNet')
    # models whose forward signature is forward(x)
    X_ONLY_MODELS = ('Linear', 'MLP', 'SegRNN', 'TST', 'SparseTSF')

    def __init__(self, args):
        super(Exp_Main, self).__init__(args)
        # parameter-free Seq2Peak decoder, used for the ground-truth peaks as well
        self.seq2peak = Seq2Peak(self.args.cycle)

    def _build_model(self):
        model_dict = {
            'Autoformer': Autoformer,
            'Transformer': Transformer,
            'Informer': Informer,
            'DLinear': DLinear,
            'NLinear': NLinear,
            'Linear': Linear,
            'PatchTST': PatchTST,
            'SegRNN': SegRNN,
            'CycleNet': CycleNet,
            'TQNet': TQNet,
            'LDLinear': LDLinear,
            'SparseTSF': SparseTSF,
            'RLinear': RLinear,
            'RMLP': RMLP,
            'CPNet': CPNet,
            'CycleiTransformer': CycleiTransformer
        }

        # ---- Module 1: ACF-based cycle detection (Section 4.2) ----
        # Runs before the backbone is built, so the detected period T is the prior
        # shared by the learnable cyclic template and the Seq2Peak decoder.
        self.args.cycle = resolve_cycle_length(self.args)

        model = model_dict[self.args.model].Model(self.args).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self):
        if self.args.loss == 'huber':
            criterion = nn.HuberLoss(delta=self.args.huber_delta)
        else:
            criterion = nn.MSELoss()
        return criterion

    def _forward(self, batch_x, batch_x_mark, dec_inp, batch_y_mark, batch_cycle):
        """Run one forward pass for any registered model.

        Returns a pair (sequence prediction, peak prediction). The peak entry is
        None when the model does not implement the peak-aware decoder.
        """

        def _call_model():
            if any(name in self.args.model for name in self.CYCLE_MODELS):
                return self.model(batch_x, batch_cycle)
            if any(name in self.args.model for name in self.X_ONLY_MODELS):
                return self.model(batch_x)
            if self.args.output_attention:
                return self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
            return self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

        with torch.cuda.amp.autocast(enabled=bool(self.args.use_amp)):
            outputs = _call_model()

        if isinstance(outputs, tuple):
            return outputs[0], outputs[1]
        return outputs, None

    def _prepare_targets(self, outputs, outputs_peak, batch_y):
        """Slice to the prediction horizon and build both peak tensors."""
        f_dim = -1 if self.args.features == 'MS' else 0
        outputs = outputs[:, -self.args.pred_len:, f_dim:]
        batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

        if outputs_peak is None:
            outputs_peak = self.seq2peak(outputs)
        else:
            outputs_peak = outputs_peak[..., f_dim:]
        true_peak = self.seq2peak(batch_y)
        return outputs, outputs_peak, batch_y, true_peak

    def _hybrid_loss(self, criterion, outputs, outputs_peak, batch_y, true_peak):
        """Peak-aware hybrid loss of Eq. (9): alpha * L_seq + (1 - alpha) * L_peak."""
        l_seq = criterion(outputs, batch_y)
        l_peak = criterion(outputs_peak, true_peak)
        return self.args.alpha * l_seq + (1.0 - self.args.alpha) * l_peak

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, batch_cycle) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                batch_cycle = batch_cycle.int().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                outputs, outputs_peak = self._forward(batch_x, batch_x_mark, dec_inp, batch_y_mark, batch_cycle)
                outputs, outputs_peak, batch_y, true_peak = self._prepare_targets(outputs, outputs_peak, batch_y)
                loss = self._hybrid_loss(criterion, outputs, outputs_peak, batch_y, true_peak)

                total_loss.append(loss.item())
        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        scheduler = lr_scheduler.OneCycleLR(optimizer=model_optim,
                                            steps_per_epoch=train_steps,
                                            pct_start=self.args.pct_start,
                                            epochs=self.args.train_epochs,
                                            max_lr=self.args.learning_rate)

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []

            self.model.train()
            epoch_time = time.time()
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, batch_cycle) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()
                batch_x = batch_x.float().to(self.device)

                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                batch_cycle = batch_cycle.int().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                outputs, outputs_peak = self._forward(batch_x, batch_x_mark, dec_inp, batch_y_mark, batch_cycle)
                outputs, outputs_peak, batch_y, true_peak = self._prepare_targets(outputs, outputs_peak, batch_y)
                loss = self._hybrid_loss(criterion, outputs, outputs_peak, batch_y, true_peak)
                train_loss.append(loss.item())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    model_optim.step()

                if self.args.lradj == 'TST':
                    adjust_learning_rate(model_optim, scheduler, epoch + 1, self.args, printout=False)
                    scheduler.step()

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            test_loss = self.vali(test_data, test_loader, criterion)

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss, test_loss))
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            if self.args.lradj != 'TST':
                adjust_learning_rate(model_optim, scheduler, epoch + 1, self.args)
            else:
                print('Updating learning rate to {}'.format(scheduler.get_last_lr()[0]))

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path, map_location=self.device))

        return self.model

    def test(self, setting, test=0):
        """Evaluate on the test split and report both sequence and peak metrics.

        Output shape with N test samples and C channels:
            pred / true:      (N, pred_len, C)
            peak_pred / peak_true: (N, ceil(pred_len / T), C)
        The last step of x[i] is adjacent to the first step of true[i].
        """
        test_data, test_loader = self._get_data(flag='test')

        if test:
            print('loading model')
            best_model_path = os.path.join(self.args.checkpoints, setting, 'checkpoint.pth')
            self.model.load_state_dict(torch.load(best_model_path, map_location=self.device))

        preds = []
        trues = []
        inputx = []
        peak_preds = []
        peak_trues = []

        output_root = self.args.results_dir
        os.makedirs(output_root, exist_ok=True)
        visual_path = os.path.join(output_root, 'visual', setting)
        if self.args.save_visual:
            os.makedirs(visual_path, exist_ok=True)

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, batch_cycle) in enumerate(test_loader):
                # batch_x: (B, seq_len, C)  batch_y: (B, pred_len, C)
                # batch_x_mark / batch_y_mark: (B, L, 4)  batch_cycle: (B,) cycle phase
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                batch_cycle = batch_cycle.int().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                outputs, outputs_peak = self._forward(batch_x, batch_x_mark, dec_inp, batch_y_mark, batch_cycle)
                outputs, outputs_peak, batch_y, true_peak = self._prepare_targets(outputs, outputs_peak, batch_y)

                peak_pred = outputs_peak
                peak_true = true_peak

                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()
                peak_pred = peak_pred.detach().cpu().numpy()
                peak_true = peak_true.detach().cpu().numpy()

                pred = outputs
                true = batch_y

                preds.append(pred)
                trues.append(true)
                peak_preds.append(peak_pred)
                peak_trues.append(peak_true)
                inputx.append(batch_x.detach().cpu().numpy())

                if self.args.save_visual and i % 5 == 0:
                    input = batch_x.detach().cpu().numpy()
                    gt = np.concatenate((input[0, :, -1], true[0, :, -1]), axis=0)
                    pd = np.concatenate((input[0, :, -1], pred[0, :, -1]), axis=0)
                    visual(gt, pd, os.path.join(visual_path, str(i) + '.pdf'))
                    np.savetxt(os.path.join(visual_path, str(i) + '.txt'), pd)
                    np.savetxt(os.path.join(visual_path, str(i) + 'true.txt'), gt)

        if self.args.test_flop:
            test_params_flop(self.model, (batch_x.shape[1], batch_x.shape[2]))
            exit()

        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        inputx = np.concatenate(inputx, axis=0)
        peak_preds = np.concatenate(peak_preds, axis=0)
        peak_trues = np.concatenate(peak_trues, axis=0)

        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        inputx = inputx.reshape(-1, inputx.shape[-2], inputx.shape[-1])

        mae, mse, rmse, mape, mspe, rse, corr = metric(preds, trues)
        peak_mae, peak_mse, _, _, _, _, _ = metric(peak_preds, peak_trues)
        print('mse:{}, mae:{}'.format(mse, mae))
        print('peak_mse:{}, peak_mae:{}'.format(peak_mse, peak_mae))

        with open(os.path.join(output_root, 'result.txt'), 'a') as f:
            f.write('time: ' + datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S') + '\n')
            f.write(setting + "  \n")
            f.write('cycle:{}'.format(self.args.cycle))
            f.write('\n')
            f.write('alpha:{}, mse:{}, mae:{}'.format(self.args.alpha, mse, mae))
            f.write('\n')
            f.write('peak_mse:{}, peak_mae:{}'.format(peak_mse, peak_mae))
            f.write('\n\n')

        if self.args.save_arrays:
            array_path = os.path.join(output_root, setting)
            os.makedirs(array_path, exist_ok=True)
            with open(os.path.join(array_path, 'metrics.json'), 'w') as f:
                json.dump({
                    'mse': float(mse), 'mae': float(mae), 'rmse': float(rmse),
                    'mape': float(mape), 'mspe': float(mspe),
                    'peak_mse': float(peak_mse), 'peak_mae': float(peak_mae),
                    'cycle': int(self.args.cycle), 'alpha': float(self.args.alpha),
                }, f, indent=2)
            np.save(os.path.join(array_path, 'pred.npy'), preds)
            np.save(os.path.join(array_path, 'true.npy'), trues)
            np.save(os.path.join(array_path, 'x.npy'), inputx)
            np.save(os.path.join(array_path, 'peak_pred.npy'), peak_preds)
            np.save(os.path.join(array_path, 'peak_true.npy'), peak_trues)
        return

    def predict(self, setting, load=False):
        pred_data, pred_loader = self._get_data(flag='pred')

        if load:
            best_model_path = os.path.join(self.args.checkpoints, setting, 'checkpoint.pth')
            self.model.load_state_dict(torch.load(best_model_path, map_location=self.device))

        preds = []

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, batch_cycle) in enumerate(pred_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                batch_cycle = batch_cycle.int().to(self.device)

                # decoder input
                dec_inp = torch.zeros([batch_y.shape[0], self.args.pred_len, batch_y.shape[2]]).float().to(
                    batch_y.device)
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                outputs, _ = self._forward(batch_x, batch_x_mark, dec_inp, batch_y_mark, batch_cycle)
                preds.append(outputs.detach().cpu().numpy())

        preds = np.array(preds)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])

        folder_path = os.path.join(self.args.results_dir, setting)
        os.makedirs(folder_path, exist_ok=True)
        np.save(os.path.join(folder_path, 'real_prediction.npy'), preds)

        return
