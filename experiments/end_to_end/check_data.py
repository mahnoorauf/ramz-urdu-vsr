import ramz_common as rc
import torch

print("torch", torch.__version__, "| cuda", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU")

root = r"D:\GPU_Projects\ramz\data\data_B\ramz_export_v1_6b20306"
df = rc.load_index(root)
print(df.shape, df.speaker_id.nunique(), int(df.scored.sum()))
for k in range(5):
    print(k, [len(x) for x in rc.fold_indices(df, k)])