"""Export emotion2vec+ base to ONNX for the browser demo (static Hugging Face Space).

  python demo/export_e2v.py      -> demo/model/resona_ssl.onnx (int8, input "wav" [1, samples],
                                    output "logits" [1, 6] in demo EMOTIONS order)
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import resona.features  # noqa: F401  (soxr stand-in, needed before funasr loads)
from demo.server import E2V_LABELS, E2V_MODEL

OUT = Path(__file__).resolve().parent / "model" / "resona_ssl.onnx"


class E2V(torch.nn.Module):
    """Raw 16 kHz wav -> 6 emotion logits, same maths as funasr's Emotion2vec.inference."""

    def __init__(self, m, labels):
        super().__init__()
        self.m = m
        self.register_buffer("idx", torch.tensor([labels.index(e) for e in E2V_LABELS]))

    def forward(self, wav):
        if self.m.cfg.normalize:
            # F.layer_norm over the whole clip, written out: it can't export with a dynamic length
            mean, var = wav.mean(dim=1, keepdim=True), wav.var(dim=1, keepdim=True, unbiased=False)
            wav = (wav - mean) / torch.sqrt(var + 1e-5)
        x = self.m.extract_features(wav, padding_mask=None)["x"].mean(dim=1)
        return self.m.proj(x)[:, self.idx]


def main():
    from funasr import AutoModel
    from onnxruntime.quantization import QuantType, quantize_dynamic

    am = AutoModel(model=E2V_MODEL, hub="hf", disable_update=True, log_level="ERROR")
    labels = [lab.split("/")[-1] for lab in am.kwargs["tokenizer"].token_list]
    net = E2V(am.model.eval(), labels).eval()
    fp32 = OUT.with_suffix(".fp32.onnx")
    with torch.no_grad():
        torch.onnx.export(net, (torch.randn(1, 48000) * 0.05,), str(fp32), input_names=["wav"],
                          output_names=["logits"], dynamic_axes={"wav": {1: "samples"}},
                          opset_version=17, dynamo=False)
    # Matmul-only int8: quantising the conv front end too broke agreement (see PROGRESS.md).
    quantize_dynamic(str(fp32), str(OUT), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])
    fp32.unlink()
    fp32.with_suffix(".onnx.data").unlink(missing_ok=True)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
