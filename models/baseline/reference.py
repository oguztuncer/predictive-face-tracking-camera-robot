"""100 ms için dört nedensel referans. Gelecekteki ölçümler bu arayüze girmez."""
from dataclasses import dataclass

METHODS = ("position", "velocity_lk", "velocity_yunet", "kalman")
WINDOWS_MS = (80, 120, 160, 240, 320, 480, 640, 800, 1000)
HORIZON_S = 0.1


@dataclass(frozen=True, slots=True)
class Observation:
    ns: int
    face: tuple | None
    velocity: tuple | None
    kalman_future: tuple | None


def velocity_forecast(face, velocity):
    return tuple(x + HORIZON_S*v for x,v in zip(face,velocity))


def yunet_forecast(now, past, window_ms):
    """Pencerenin en eski tekil ölçümü ile güncel merkez arasındaki sekant hızı."""
    dt = now.ns - past.ns
    if not 0 < dt <= window_ms*1_000_000 or not now.face or not past.face:
        raise ValueError("Geçersiz YuNet geçmişi")
    v = tuple((x-y)*1e9/dt for x,y in zip(now.face,past.face))
    return velocity_forecast(now.face,v)


def forecasts(now, past, window_ms):
    if not (now.face and now.velocity and now.kalman_future):
        raise ValueError("Eksik ortak tahmin girdisi")
    return dict(position=now.face,velocity_lk=velocity_forecast(now.face,now.velocity),
                velocity_yunet=yunet_forecast(now,past,window_ms),kalman=now.kalman_future)
