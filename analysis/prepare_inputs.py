"""Create the numeric input release from the restricted study file. No text vocabulary is written."""
from pathlib import Path
import argparse
import numpy as np
from corpus import load, indices, vocab_for, tok

def encode(series, vocab):
    vectors = np.zeros((len(series), 32), dtype=np.uint16)
    for i, text in enumerate(series):
        ids = [vocab.get(t, 1) for t in tok(text)[:32]]
        vectors[i, :len(ids)] = ids
    return vectors

def export(study, folder):
    frame = load(study)
    train, _, _ = indices(frame)
    vocab = vocab_for(frame, train)
    assert len(vocab) + 2 == 3633
    folder.mkdir(parents=True, exist_ok=True)
    frame[['record_id', 'source', 'stance', 'split', 'source_group', 'generation_method',
           'topic', 'contrast_group', 'label_review']].to_csv(folder / 'records.csv', index=False)
    synth = frame.loc[frame.source.eq('synthetic'), ['record_id', 'brand_tweet', 'customer_reply']]
    assert len(synth) == 30000 and synth.record_id.str.startswith('SYN').all()
    synth.to_csv(folder / 'generated_messages.csv', index=False)
    np.savez_compressed(folder / 'tokens.npz',
                        brand=encode(frame.b, vocab), reply=encode(frame.r, vocab),
                        record_id=frame.record_id.to_numpy(dtype='U16'))
    print('Exported', len(frame), 'pairs with 32 positions per role.')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    export(args.study, args.destination)
