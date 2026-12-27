"""CPU encoder used for the standalone CookMate snapshot."""

from pathlib import Path
import numpy as np
import onnxruntime as ort

ort.disable_telemetry_events()
from tokenizers import Tokenizer


class Encoder:
    def __init__(self, directory):
        p = Path(directory)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 5
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.model = ort.InferenceSession(
            str(p / "model_quantized.onnx"),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.tok = Tokenizer.from_file(str(p / "tokenizer.json"))

    def encode(self, text):
        x = np.array([self.tok.encode(text).ids], np.int64)
        a = {
            "input_ids": x,
            "attention_mask": np.ones_like(x),
            "position_ids": np.arange(x.shape[1], dtype=np.int64)[None, :],
        }
        for t in self.model.get_inputs():
            if t.name.startswith("past_key_values."):
                a[t.name] = np.zeros((1, 8, 0, 128), np.float32)
        v = self.model.run(
            [self.model.get_outputs()[0].name],
            {t.name: a[t.name] for t in self.model.get_inputs()},
        )[0][0]
        if v.ndim == 2:
            v = v[-1]
        assert v.shape == (1024,) and np.isfinite(v).all() and np.linalg.norm(v) > 0
        return v / np.linalg.norm(v)
