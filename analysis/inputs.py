"""Load the frozen neural inputs in study order. The vocabulary is not required."""
from pathlib import Path
import numpy as np
import pandas as pd

def load_arrays(directory):
    path = Path(directory)
    records = pd.read_csv(path/'records.csv', dtype=str, keep_default_na=False)
    records['y'] = records.stance.astype('int64')
    assert records.record_id.is_unique and len(records) == 42289
    assert set(records.y) == {0,1,2}
    assert records.split.value_counts().to_dict() == {'train':38644, 'validation':1218, 'test':2427}
    source = records.loc[records.source.eq('original')]
    generated = records.loc[records.source.eq('synthetic')]
    assert len(source) == 12289 and len(generated) == 30000
    assert source.source_group.nunique() == 3648
    assert source.groupby('source_group').split.nunique().max() == 1
    assert generated.split.eq('train').all() and generated.groupby('y').size().tolist() == [10000]*3
    with np.load(path/'tokens.npz', allow_pickle=False) as tensors:
        np.testing.assert_array_equal(records.record_id.to_numpy(), tensors['record_id'])
        brand, reply = [tensors[key].astype(np.int64) for key in ('brand', 'reply')]
    for arr in (brand, reply):
        assert arr.shape == (len(records),32) and arr.min() >= 0 and arr.max() < 3633
        assert (arr[:,0] != 0).all() and not ((arr[:,:-1] == 0) & (arr[:,1:] != 0)).any()
    return records, brand, reply
