
import os, time, threading, requests
from http.server import BaseHTTPRequestHandler, HTTPServer
import yfinance as yf
import pandas as pd
import lightgbm as lgb
from datetime import datetime, timezone

ACTIVOS = ["EURJPY=X","USDJPY=X","GBPJPY=X"]
DATOS = ["ret1","ret2","ret3","cuerpo_pct","mecha_sup_pct","mecha_inf_pct","vol20","bollinger","rsi","hora"]
ultima_senal = {}

def avisar(texto):
    print(texto, flush=True)
    token = os.getenv("TELEGRAM_TOKEN")
    chat = os.getenv("TELEGRAM_CHAT_ID")
    if token and chat:
        requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                      data={"chat_id": chat, "text": texto}, timeout=20)

def preparar(d):
    d.columns = [c[0] if isinstance(c, tuple) else c for c in d.columns]
    d = d.dropna().copy()
    ret = d["Close"].pct_change()
    d["ret1"], d["ret2"], d["ret3"] = ret, ret.shift(1), ret.shift(2)
    rango = d["High"] - d["Low"]
    d["cuerpo_pct"] = (d["Close"]-d["Open"])/rango
    d["mecha_sup_pct"] = (d["High"]-d[["Open","Close"]].max(axis=1))/rango
    d["mecha_inf_pct"] = (d[["Open","Close"]].min(axis=1)-d["Low"])/rango
    d["vol20"] = ret.rolling(20).std()
    media, desv = d["Close"].rolling(20).mean(), d["Close"].rolling(20).std()
    d["bollinger"] = (d["Close"]-media)/(2*desv)
    delta = d["Close"].diff()
    sube = delta.clip(lower=0).rolling(14).mean()
    baja = (-delta.clip(upper=0)).rolling(14).mean()
    d["rsi"] = 100-(100/(1+sube/baja))
    d["hora"] = d.index.hour
    d["respuesta"] = (d["Close"].shift(-1) > d["Open"].shift(-1)).astype(int)
    d["mov"] = d["Close"].shift(-1) - d["Open"].shift(-1)
    return d

def revisar(activo):
    d = yf.download(activo, period="730d", interval="1h", progress=False)
    d = preparar(d)
    ultimo_momento = str(d.index[-1])
    if ultima_senal.get(activo) == ultimo_momento:
        return
    entrenar = d[(d["mov"] != 0)].dropna()
    modelo = lgb.LGBMClassifier(n_estimators=200, max_depth=3, learning_rate=0.03,
                                num_leaves=15, min_child_samples=80, reg_lambda=5, verbose=-1)
    modelo.fit(entrenar[DATOS], entrenar["respuesta"])
    ultima = d[DATOS].dropna().iloc[[-1]]
    prob_sube = float(modelo.predict_proba(ultima)[0][1])
    nombre = activo.replace("=X","")
    if prob_sube >= 0.62:
        avisar(f"{nombre} 1h: COMPRAR / SUBE {prob_sube*100:.1f}%")
        ultima_senal[activo] = ultimo_momento
    elif prob_sube <= 0.38:
        avisar(f"{nombre} 1h: VENDER / BAJA {(1-prob_sube)*100:.1f}%")
        ultima_senal[activo] = ultimo_momento
    else:
        print(nombre, "sin senal", round(prob_sube*100,1), flush=True)

class Web(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"Bot prendido")
    def log_message(self, *a): pass

threading.Thread(target=lambda: HTTPServer(("0.0.0.0", int(os.getenv("PORT",10000))), Web).serve_forever(), daemon=True).start()
avisar("Bot JPY prendido. Reviso cada 15 minutos, solo aviso si pasa 62%.")
while True:
    for activo in ACTIVOS:
        try: revisar(activo)
        except Exception as e: print("Error", activo, e, flush=True)
    time.sleep(900)
