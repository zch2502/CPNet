from data_provider.data_loader import Dataset_ETT_hour, Dataset_ETT_minute, Dataset_Custom, Dataset_Pred, Dataset_Solar, Dataset_PEMS
from torch.utils.data import DataLoader

data_dict = {
    'ETTh1': Dataset_ETT_hour,
    'ETTh2': Dataset_ETT_hour,
    'ETTm1': Dataset_ETT_minute,
    'ETTm2': Dataset_ETT_minute,
    'custom': Dataset_Custom,
    'Solar': Dataset_Solar,
    'PEMS': Dataset_PEMS
}


def build_dataset(args, flag):
    """Build the dataset of `flag` without wrapping it in a DataLoader.

    The ACF cycle detector uses this entry point to read the training split
    before the model is instantiated.
    """
    Data = Dataset_Pred if flag == 'pred' else data_dict[args.data]
    timeenc = 0 if args.embed != 'timeF' else 1

    # The loaders need a positive cycle length to build the phase index. Before
    # the ACF module has run, --cycle is 0, so a placeholder of 1 is used.
    cycle = int(getattr(args, 'cycle', 0) or 0)
    data_set = Data(
        root_path=args.root_path,
        data_path=args.data_path,
        flag=flag,
        size=[args.seq_len, args.label_len, args.pred_len],
        features=args.features,
        target=args.target,
        timeenc=timeenc,
        freq=args.freq,
        cycle=cycle if cycle > 0 else 1
    )
    return data_set


def data_provider(args, flag):
    if flag == 'test':
        shuffle_flag = False
        drop_last = False
        batch_size = args.batch_size
    elif flag == 'pred':
        shuffle_flag = False
        drop_last = False
        batch_size = 1
    else:
        shuffle_flag = True
        drop_last = True
        batch_size = args.batch_size

    data_set = build_dataset(args, flag)
    print(flag, len(data_set))
    data_loader = DataLoader(
        data_set,
        batch_size=batch_size,
        shuffle=shuffle_flag,
        num_workers=args.num_workers,
        drop_last=drop_last)
    return data_set, data_loader
