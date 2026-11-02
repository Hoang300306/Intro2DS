"""Create a small LMDB subset from train_no_test_af for A3 smoke training.

Copies the first N records (default: 480 = 10 batches of batch_size=48) from
SRC_DIR/train.lmdb into DST_DIR/train.lmdb with sequential ASCII keys '0'..'N-1'
(as unimol/data/lmdb_dataset.py expects), and copies valid.lmdb, dict_mol.txt, and
dict_pkt.txt into DST_DIR.

Usage:
  python make_smoke_subset.py train_no_test_af train_smoke 480
"""
import hashlib
import os
import shutil
import sys
import lmdb

src_dir = sys.argv[1]
dst_dir = sys.argv[2]
n_train = int(sys.argv[3]) if len(sys.argv) > 3 else 480

os.makedirs(dst_dir, exist_ok=True)
for fname in ("dict_mol.txt", "dict_pkt.txt"):
    shutil.copy2(os.path.join(src_dir, fname), os.path.join(dst_dir, fname))


def slice_lmdb(src_path: str, dst_path: str, max_records: int) -> int:
    for p in (dst_path, dst_path + "-lock"):
        if os.path.exists(p):
            os.remove(p)
    env_in = lmdb.open(
        src_path,
        subdir=False,
        readonly=True,
        lock=False,
        readahead=False,
        meminit=False,
        max_readers=256,
    )
    env_out = lmdb.open(
        dst_path,
        subdir=False,
        map_size=1024 * 1024 * 1024,  # 1 GB max map size
        readonly=False,
        lock=True,
    )
    count = 0
    h = hashlib.sha256()
    with env_in.begin() as txn_in, env_out.begin(write=True) as txn_out:
        for _, v in txn_in.cursor():
            key_out = str(count).encode("ascii")
            txn_out.put(key_out, v)
            h.update(key_out)
            h.update(v)
            count += 1
            if count >= max_records:
                break
    env_out.sync()
    env_out.close()
    env_in.close()
    file_sha = hashlib.sha256(open(dst_path, "rb").read()).hexdigest()
    print(f"{dst_path}: wrote {count} records (content_sha256={h.hexdigest()}, file_sha256={file_sha})")
    return count


slice_lmdb(os.path.join(src_dir, "train.lmdb"), os.path.join(dst_dir, "train.lmdb"), n_train)
shutil.copy2(os.path.join(src_dir, "valid.lmdb"), os.path.join(dst_dir, "valid.lmdb"))
print("Smoke dataset ready in:", dst_dir)

