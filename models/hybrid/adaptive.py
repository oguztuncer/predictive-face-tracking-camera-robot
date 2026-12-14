"""Hedeflerden bağımsız, geçerli geçmiş varsa hızla seçim yapan tahminci."""
import numpy as np

from models.deep_learning.network import predict as recurrent
from models.machine_learning.train import predict as regress


def routes(current, history_ok, threshold):
    """Dokuz girdinin 6 ve 7. indisleri o anki LK hızlarıdır."""
    valid=np.isfinite(current).all(axis=1)
    speed=np.hypot(current[:,6],current[:,7])
    return np.select([~valid, ~history_ok, speed>=threshold],
                     ["no_prediction","lr_no_window","lr_speed"],default="lstm")


def combine(current, history_ok, lr, lstm, threshold):
    """Önceden hesaplanan doğrulama tahminleriyle eşik karşılaştırması."""
    choice=routes(current,history_ok,threshold)
    pred=np.full((len(current),2),np.nan)
    linear=np.isin(choice,["lr_no_window","lr_speed"])
    pred[linear]=lr[linear]
    pred[choice=="lstm"]=lstm[choice=="lstm"]
    return choice,pred


class Adaptive:
    """Tek tahmin çağrısında yalnızca seçilen modeli çalıştırır.

    window, çağıranın iz ve zaman sürekliliğini doğruladığı, mevcut kareyle
    biten kronolojik penceredir. Süreklilik yoksa None geçirilir.
    """
    def __init__(self,lr,net,cfg,threshold):
        self.lr,self.net,self.cfg,self.threshold=lr,net,cfg,threshold

    def predict_one(self,current,window=None):
        ready=(window is not None and window.shape==(self.cfg["window"],9)
               and np.isfinite(window).all() and np.array_equal(window[-1],current))
        method=routes(current[None,:],np.array([ready]),self.threshold)[0]
        if method=="no_prediction":
            return method,None
        if method=="lstm":
            return method,recurrent(self.net,self.cfg,window[None,:,:])[0]
        return method,regress(self.lr,current[None,:])[0]
