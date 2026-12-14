"""Yalnızca sentetik girdilerle çevrimdışı çıkarım. Kayıt, ağ veya eğitim yok."""
from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np

from models.deep_learning.network import restore
from models.hybrid.adaptive import Adaptive
from models.machine_learning.train import predict

ROOT = Path(__file__).resolve().parent


def main():
    files = (ROOT / "models/SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for line in files:
        expected, name = line.split("  ", 1)
        if sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Dosya özeti uyuşmuyor {name}")

    folder = ROOT / "models/machine_learning/artifacts"
    lr = joblib.load(folder / "lr_delta.joblib")
    rf = joblib.load(folder / "rf_delta_5.joblib")
    net, cfg = restore(ROOT / "models/deep_learning/artifacts", "lstm_w5_h32")
    hybrid = Adaptive(lr, net, cfg, threshold=10)
    # Aynı izde, 40 ms aralıklı, dokuz girdisi de geçerli beş yapay kare.
    for speed in (4, 10):
        window = np.array([[40, 320 + i * .04 * speed, 240, 72, 80, .83, speed, 0, 35]
                           for i in range(5)], dtype=float)
        current = window[-1]
        route, xy = hybrid.predict_one(current, window)
        print(speed, "px/s", route, np.round(xy, 3))
    print("Geçmiş yok", hybrid.predict_one(current, None)[0])
    print("RF Delta", np.round(predict(rf, current[None, :])[0], 3))


if __name__ == "__main__":
    main()
