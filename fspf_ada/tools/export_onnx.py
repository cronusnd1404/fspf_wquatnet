"""PERF-03: export recognizer student (PyTorch) sang ONNX.

ONNX cho phép chạy bằng onnxruntime/TensorRT, thường nhanh hơn PyTorch khi inference.

    python3 fspf_ada/tools/export_onnx.py --recognizer adadistill_iresnet18 \
        --out fspf_ada/weights/exported/iresnet18.onnx

Sau khi export, benchmark FPS/accuracy giữa PyTorch và ONNX trước khi đổi runtime.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def parse_args():
    p = argparse.ArgumentParser(description="Export recognizer -> ONNX")
    p.add_argument(
        "--recognizer",
        default="adadistill_iresnet18",
        choices=["adadistill_iresnet18", "adadistill_mfn", "adaface_ir50"],
    )
    p.add_argument("--out", default=None)
    p.add_argument("--opset", type=int, default=13)
    return p.parse_args()


def main():
    args = parse_args()
    import torch

    from src.recognizer import FaceRecognizer

    rec = FaceRecognizer(preset=args.recognizer, strict=True)
    if not rec._model_loaded:
        print("Recognizer chưa load được weight. Dừng.")
        return 1

    out = Path(args.out) if args.out else (
        Path(__file__).resolve().parents[1] / "weights" / "exported" / f"{args.recognizer}.onnx"
    )
    out.parent.mkdir(parents=True, exist_ok=True)

    dummy = torch.randn(1, 3, 112, 112, device=rec.device)
    model = rec.model
    model.eval()

    class _EmbeddingOnly(torch.nn.Module):
        """Một số model trả (embedding, norm); ONNX chỉ cần embedding."""

        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            out = self.m(x)
            return out[0] if isinstance(out, tuple) else out

    torch.onnx.export(
        _EmbeddingOnly(model),
        dummy,
        str(out),
        input_names=["input"],
        output_names=["embedding"],
        dynamic_axes={"input": {0: "batch"}, "embedding": {0: "batch"}},
        opset_version=args.opset,
    )
    print(f"Đã export {args.recognizer} -> {out}")
    print("Kiểm tra: python3 -c \"import onnx; onnx.checker.check_model('%s')\"" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
