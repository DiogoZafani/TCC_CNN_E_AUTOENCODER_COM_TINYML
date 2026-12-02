"""Dashboard and MQTT collector for the UrbanSound8K physical test.

Run the UI with the application environment from Implementacao_ESP32:
``../Implementacao_ESP32/.venv/bin/streamlit run dashboard.py``.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import socket
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
import usb_collector


RUN = Path(__file__).resolve().parent
DB_PATH = Path(os.getenv("TCC_US8K_DB", str(RUN / "runtime" / "results.sqlite")))
MQTT_HOST = os.getenv("TCC_US8K_MQTT_HOST", "127.0.0.1")
MQTT_PORT = int(os.getenv("TCC_US8K_MQTT_PORT", "1883"))
TRANSPORT = os.getenv("TCC_US8K_TRANSPORT", "usb").lower()
SERIAL_PORT = os.getenv("TCC_US8K_SERIAL_PORT", "")
READ_ONLY = os.getenv("TCC_US8K_READ_ONLY", "0").lower() in {"1", "true", "yes"}
LABELS = {0: "Sons_Urbanos", 1: "Sirene"}


def now():
    return datetime.now(timezone.utc).isoformat()


def json_object(value):
    if isinstance(value, dict):
        return value
    try:
        return json.loads(value or "{}")
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}


def prediction_label(value):
    try:
        return LABELS.get(int(value), "Desconhecido")
    except (TypeError, ValueError):
        return "Desconhecido"


def local_time(value):
    if not value:
        return "—"
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if parsed.tzinfo:
            parsed = parsed.astimezone()
        return parsed.strftime("%d/%m/%Y %H:%M:%S")
    except ValueError:
        return str(value)


def milliseconds(value):
    try:
        return f"{float(value) / 1000.0:.2f} ms"
    except (TypeError, ValueError):
        return "—"


def number(value, suffix=""):
    try:
        return f"{float(value):,.0f}{suffix}".replace(",", ".")
    except (TypeError, ValueError):
        return "—"


def broker_reachable():
    try:
        with socket.create_connection((MQTT_HOST, MQTT_PORT), timeout=0.35):
            return True
    except OSError:
        return False


def discover_usb_devices():
    """List locally connected Espressif USB serial devices.

    This confirms physical USB presence. The device ID is accepted
    automatically after the firmware publishes its /status message.
    """
    try:
        from serial.tools import list_ports
    except ImportError:
        return []
    found = []
    for port in list_ports.comports():
        text = " ".join(str(part or "") for part in (port.device, port.description, port.manufacturer)).lower()
        if "espressif" in text or "usbmodem" in text or port.vid == 0x303A:
            found.append({
                "device": port.device,
                "description": port.description or "USB serial",
                "serial_number": port.serial_number or "não informado",
            })
    return found


def selected_serial_port():
    if SERIAL_PORT:
        return SERIAL_PORT
    devices = discover_usb_devices()
    return devices[0]["device"] if devices else ""


def db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH, timeout=15)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript("""
    CREATE TABLE IF NOT EXISTS events (
      id INTEGER PRIMARY KEY AUTOINCREMENT, device_id TEXT NOT NULL, seq INTEGER,
      approach TEXT NOT NULL, prediction INTEGER NOT NULL, score REAL NOT NULL,
      threshold REAL, received_at TEXT NOT NULL, latency_json TEXT, quality_json TEXT,
      hardware_json TEXT, raw_json TEXT NOT NULL, human_correct INTEGER, corrected_label INTEGER
    );
    CREATE TABLE IF NOT EXISTS device_status (
      device_id TEXT PRIMARY KEY, approach TEXT, payload TEXT NOT NULL, received_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS run_summaries (
      id INTEGER PRIMARY KEY AUTOINCREMENT, device_id TEXT, approach TEXT, payload TEXT NOT NULL,
      received_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS rejected (id INTEGER PRIMARY KEY AUTOINCREMENT, topic TEXT, reason TEXT, received_at TEXT);
    """)
    return con


def _valid_event(event):
    required = ("device_id", "approach", "prediction", "score", "timestamp")
    if any(k not in event for k in required):
        raise ValueError("evento sem campos obrigatórios")
    if event["approach"] not in {"cnn", "autoencoder"}:
        raise ValueError("abordagem inválida")
    if int(event["prediction"]) not in {0, 1}:
        raise ValueError("predição inválida")
    if float(event["score"]) < 0:
        raise ValueError("score inválido")


def ingest_event(con, event):
    _valid_event(event)
    # Device uptime (milliseconds) is not a wall-clock timestamp.
    timestamp = event.get("timestamp")
    received_at = timestamp if isinstance(timestamp, str) and "T" in timestamp else now()
    with con:
        con.execute("""INSERT INTO events(device_id,seq,approach,prediction,score,threshold,received_at,
          latency_json,quality_json,hardware_json,raw_json) VALUES(?,?,?,?,?,?,?,?,?,?,?)""", (
            str(event["device_id"]), event.get("seq"), str(event["approach"]), int(event["prediction"]),
            float(event["score"]), event.get("threshold"), received_at,
            json.dumps(event.get("latency", event.get("timing", {}))),
            json.dumps(event.get("audio_quality", event.get("quality", {}))),
            json.dumps(event.get("hardware", {})), json.dumps(event, ensure_ascii=False),
        ))


def ingest_message(topic, payload):
    con = db()
    try:
        event = json.loads(payload)
        if topic.endswith("/event"):
            ingest_event(con, event)
        elif topic.endswith("/status"):
            with con:
                con.execute("INSERT OR REPLACE INTO device_status VALUES(?,?,?,?)", (
                    str(event["device_id"]), event.get("approach"), json.dumps(event), now()))
        elif topic.endswith("/summary"):
            with con:
                con.execute("INSERT INTO run_summaries(device_id,approach,payload,received_at) VALUES(?,?,?,?)", (
                    event.get("device_id"), event.get("approach"), json.dumps(event), now()))
        else:
            raise ValueError("tópico desconhecido")
    except Exception as exc:
        with con:
            con.execute("INSERT INTO rejected(topic,reason,received_at) VALUES(?,?,?)", (topic, str(exc), now()))
    finally:
        con.close()


def start_serial_collector():
    """Read JSONL events from the locally connected ESP32-S3 USB CDC port."""
    usb_collector.start(selected_serial_port, ingest_message)


def publish_finish_usb(device_id):
    usb_collector.send({"command": "finish_run", "timestamp": now()})


def start_mqtt_collector():
    """Start a daemon MQTT listener inside Streamlit, once per process."""
    import paho.mqtt.client as mqtt
    if getattr(start_mqtt_collector, "started", False):
        return
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="urbansound8k-dashboard")
    user = os.getenv("TCC_US8K_MQTT_USER")
    if user:
        client.username_pw_set(user, os.getenv("TCC_US8K_MQTT_PASSWORD", ""))
    def on_connect(c, userdata, flags, reason, properties):
        if not reason.is_failure:
            c.subscribe("urbansound8k/+/event", qos=1)
            c.subscribe("urbansound8k/+/status", qos=1)
            c.subscribe("urbansound8k/+/summary", qos=1)
    def on_message(c, userdata, message):
        ingest_message(message.topic, message.payload.decode("utf-8"))
    client.on_connect = on_connect; client.on_message = on_message
    client.connect_async(MQTT_HOST, MQTT_PORT, 30); client.loop_start()
    start_mqtt_collector.started = True


def start_collector():
    if READ_ONLY:
        return
    if TRANSPORT in {"usb", "serial", "auto"}:
        start_serial_collector()
    if TRANSPORT in {"mqtt", "auto"}:
        start_mqtt_collector()


def publish_finish(device_id):
    if TRANSPORT in {"usb", "serial"}:
        return publish_finish_usb(device_id)
    import paho.mqtt.publish as publish
    payload = json.dumps({"command": "finish_run", "timestamp": now()})
    kwargs = {"hostname": MQTT_HOST, "port": MQTT_PORT, "topic": f"urbansound8k/{device_id}/command", "payload": payload, "qos": 1}
    user = os.getenv("TCC_US8K_MQTT_USER")
    if user:
        kwargs["auth"] = {"username": user, "password": os.getenv("TCC_US8K_MQTT_PASSWORD", "")}
    publish.single(**kwargs)


def human_label(row):
    if row["human_correct"] == 1:
        return row["prediction"]
    return row["corrected_label"]


def confirmed_metrics(frame):
    import numpy as np
    import pandas as pd
    if frame.empty:
        return None
    confirmed = frame[(frame.human_correct == 1) | frame.corrected_label.notna()].copy()
    if confirmed.empty:
        return None
    confirmed["truth"] = confirmed.apply(human_label, axis=1)
    confirmed["ok"] = confirmed.prediction == confirmed.truth
    cm = pd.crosstab(confirmed.truth, confirmed.prediction).reindex(index=[0, 1], columns=[0, 1], fill_value=0).to_numpy()
    tn, fp, fn, tp = cm.ravel()
    precision = float(tp / (tp + fp)) if tp + fp else None
    sensitivity = float(tp / (tp + fn)) if tp + fn else None
    f1 = float(2 * precision * sensitivity / (precision + sensitivity)) if precision is not None and sensitivity is not None and precision + sensitivity else None
    return {
        "n": int(len(confirmed)),
        "accuracy": float(confirmed.ok.mean()),
        "specificity": float(tn / (tn + fp)) if tn + fp else None,
        "sensitivity": sensitivity,
        "precision": precision,
        "f1": f1,
        "confusion_matrix": cm.tolist(),
    }


def update_human_label(event_id, correct, corrected_label=None):
    con = db()
    with con:
        if correct:
            con.execute("UPDATE events SET human_correct=1, corrected_label=NULL WHERE id=?", (int(event_id),))
        else:
            con.execute(
                "UPDATE events SET human_correct=0, corrected_label=? WHERE id=?",
                (int(corrected_label), int(event_id)),
            )
    con.close()


def read_runtime_data(pd):
    con = db()
    statuses = pd.read_sql_query("SELECT * FROM device_status ORDER BY received_at DESC", con)
    events = pd.read_sql_query("SELECT * FROM events ORDER BY id DESC LIMIT 300", con)
    summaries = pd.read_sql_query("SELECT * FROM run_summaries ORDER BY id DESC LIMIT 20", con)
    con.close()
    return statuses, events, summaries


def render_model_panel(st, pd, title, approach, frame):
    icon = "🧠" if approach == "cnn" else "🔍"
    with st.container(border=True):
        st.markdown(f"#### {icon} {title}")
        st.caption(
            "Classificação binária" if approach == "cnn"
            else "Detecção por erro de reconstrução"
        )
        if frame.empty:
            st.markdown(
                '<div class="empty-panel"><strong>Aguardando resposta da ESP32-S3</strong>'
                f'<br><span>Este painel será preenchido assim que chegar um evento {"USB" if TRANSPORT in {"usb", "serial"} else "MQTT"}.</span></div>',
                unsafe_allow_html=True,
            )
            empty_a, empty_b, empty_c = st.columns(3)
            empty_a.metric("Resultado atual", "—")
            empty_b.metric("Score", "—")
            empty_c.metric("Latência", "—")
            return

        latest = frame.iloc[0]
        latency = json_object(latest.latency_json)
        quality = json_object(latest.quality_json)
        hardware = json_object(latest.hardware_json)
        warning = quality.get("warnings") or quality.get("warning")
        score_title = "Probabilidade" if approach == "cnn" else "Erro de reconstrução"
        threshold = latest.threshold
        threshold_value = "Não se aplica" if approach == "cnn" or pd.isna(threshold) or float(threshold or 0) == 0 else f"{float(threshold):.4f}"
        quality_value = "Atenção" if warning or quality.get("saturated_samples", 0) or quality.get("i2s_overflows", 0) or quality.get("i2s_timeouts", 0) else "OK"
        quality_icon = "⚠️" if quality_value == "Atenção" else "✅"

        c1, c2, c3 = st.columns(3)
        c1.metric("Resultado atual", prediction_label(latest.prediction))
        c2.metric(score_title, f"{float(latest.score):.4f}")
        c3.metric("Limiar", threshold_value)
        c4, c5, c6 = st.columns(3)
        c4.metric("Horário", local_time(latest.received_at)[11:])
        c5.metric("Latência total", milliseconds(latency.get("total_us")))
        c6.metric("Qualidade do áudio", f"{quality_icon} {quality_value}")

        st.markdown("**Último processamento**")
        latency_rows = [
            {"Etapa": "Captura", "Tempo": milliseconds(latency.get("capture_us"))},
            {"Etapa": "Conversão", "Tempo": milliseconds(latency.get("conversion_us"))},
            {"Etapa": "MFCC", "Tempo": milliseconds(latency.get("mfcc_us"))},
            {"Etapa": "Preparação", "Tempo": milliseconds(latency.get("prepare_us"))},
            {"Etapa": "Inferência", "Tempo": milliseconds(latency.get("inference_us"))},
            {"Etapa": "Pós-processamento", "Tempo": milliseconds(latency.get("postprocess_us"))},
        ]
        st.dataframe(pd.DataFrame(latency_rows), hide_index=True, use_container_width=True, height=245)

        with st.expander("Qualidade do áudio e hardware do último evento"):
            q1, q2, q3, q4 = st.columns(4)
            q1.metric("Saturações", number(quality.get("saturated_samples", 0)))
            q2.metric("Estouro I²S", number(quality.get("i2s_overflows", 0)))
            q3.metric("Timeout I²S", number(quality.get("i2s_timeouts", 0)))
            q4.metric("RSSI", number(hardware.get("rssi_dbm"), " dBm"))
            if warning:
                st.warning(f"Aviso de áudio: {warning}")
            hardware_rows = [
                {"Métrica": "Arena usada", "Valor": number(hardware.get("arena_used_bytes"), " bytes")},
                {"Métrica": "Arena alocada", "Valor": number(hardware.get("arena_allocated_bytes"), " bytes")},
                {"Métrica": "RAM interna livre", "Valor": number(hardware.get("internal_free_bytes"), " bytes")},
                {"Métrica": "PSRAM livre", "Valor": number(hardware.get("psram_free_bytes"), " bytes")},
                {"Métrica": "Modelo", "Valor": number(hardware.get("model_bytes"), " bytes")},
                {"Métrica": "Firmware", "Valor": number(hardware.get("firmware_bytes"), " bytes")},
            ]
            st.dataframe(pd.DataFrame(hardware_rows), hide_index=True, use_container_width=True)

        st.markdown("**Eventos recentes deste modelo**")
        recent = []
        for _, row in frame.head(8).iterrows():
            row_quality = json_object(row.quality_json)
            row_latency = json_object(row.latency_json)
            recent.append({
                "Horário": local_time(row.received_at)[11:],
                "Resultado": prediction_label(row.prediction),
                "Score": f"{float(row.score):.4f}",
                "Latência": milliseconds(row_latency.get("total_us")),
                "Áudio": "Atenção" if row_quality.get("warnings") else "OK",
            })
        st.dataframe(pd.DataFrame(recent), hide_index=True, use_container_width=True, height=230)


def render_confirmation_queue(st, pd, events):
    st.subheader("Confirmação humana dos resultados")
    st.caption(
        "Confirme cada evento ou corrija o rótulo. Somente eventos confirmados entram nas métricas de acurácia."
    )
    if events.empty:
        st.info("Ainda não há eventos para confirmar.")
        return

    for _, row in events.head(40).iterrows():
        prediction = prediction_label(row.prediction)
        current_label = prediction if row.human_correct == 1 or not pd.isna(row.corrected_label) else "Pendente"
        status = "✅ Confirmado" if row.human_correct == 1 else ("✏️ Corrigido" if not pd.isna(row.corrected_label) else "⏳ Pendente")
        raw_event = json_object(row.raw_json)
        test_trial = raw_event.get("test_trial")
        trial_suffix = f" · teste #{int(test_trial)}" if test_trial is not None else ""
        with st.container(border=True):
            info, score_col, status_col, form_col = st.columns([2.3, 1.2, 1.5, 3.4])
            info.markdown(f"**Evento #{int(row.id)}**{trial_suffix} · {local_time(row.received_at)}")
            info.write(f"ESP32 `{row.device_id}` · {row.approach.upper()} · previsão: **{prediction}**")
            score_col.metric("Score", f"{float(row.score):.4f}")
            status_col.write(status)
            with form_col:
                with st.form(f"confirmation-{int(row.id)}", clear_on_submit=False):
                    # The options are ordered [Sirene, Sons_Urbanos], while
                    # the model uses prediction 1=Sirene and 0=Sons_Urbanos.
                    # Keep the human-confirmation radio aligned with the
                    # prediction instead of selecting the opposite class.
                    selected_index = 0 if int(row.prediction) == 1 else 1
                    if not pd.isna(row.corrected_label):
                        selected_index = 0 if int(row.corrected_label) == 1 else 1
                    corrected = st.radio(
                        "Rótulo confirmado",
                        ["Sirene", "Sons_Urbanos"],
                        index=selected_index,
                        key=f"confirmed-label-v2-{int(row.id)}",
                        horizontal=True,
                        label_visibility="collapsed",
                    )
                    ok_col, fix_col = st.columns(2)
                    correct_button = ok_col.form_submit_button("Classificação correta", use_container_width=True)
                    correction_button = fix_col.form_submit_button("Salvar correção", use_container_width=True)
                    if correct_button:
                        update_human_label(row.id, True)
                        st.rerun()
                    if correction_button:
                        update_human_label(row.id, False, 1 if corrected == "Sirene" else 0)
                        st.rerun()


def render_hardware_summary(st, pd, summaries, events):
    st.subheader("Resumo de hardware da rodada")
    if summaries.empty:
        st.info("O resumo final será exibido aqui depois de clicar em “Encerrar teste” e receber o /summary da ESP32-S3.")
        return
    summary = json_object(summaries.iloc[0].payload)
    hw = summary.get("hardware", {})
    cards = [
        ("Dispositivo", summary.get("device_id", "—")),
        ("Eventos enviados", summary.get("events_sent", "—")),
        ("Arena usada", number(hw.get("arena_used_bytes"), " bytes")),
        ("RAM interna livre", number(hw.get("internal_free_bytes"), " bytes")),
        ("PSRAM livre", number(hw.get("psram_free_bytes"), " bytes")),
        ("Modelo", number(hw.get("model_bytes"), " bytes")),
        ("Firmware", number(hw.get("firmware_bytes"), " bytes")),
        ("CPU", number(hw.get("cpu_mhz"), " MHz")),
    ]
    columns = st.columns(4)
    for index, (label, value) in enumerate(cards):
        columns[index % 4].metric(label, value)
    st.caption(f"Recebido em {local_time(summaries.iloc[0].received_at)} · modelo {summary.get('model_id', '—')}")


def run_ui():
    import pandas as pd
    import streamlit as st

    st.set_page_config(page_title="Monitoramento TinyML", page_icon="🔊", layout="wide", initial_sidebar_state="expanded")
    st.markdown(
        """
        <style>
        .block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1500px;}
        [data-testid="stMetricValue"] {font-size: 1.35rem;}
        .empty-panel {border: 1px dashed #61738a; border-radius: 10px; padding: 1.05rem; margin: .4rem 0 1rem; color: #a8b7c7; background: rgba(35, 52, 72, .35);}
        .status-pill {padding: .35rem .65rem; border-radius: 999px; display: inline-block; margin-right: .4rem; font-size: .9rem;}
        .status-ok {background: #123e31; color: #80e4bb;}
        .status-warn {background: #513d16; color: #ffd27a;}
        </style>
        """,
        unsafe_allow_html=True,
    )
    start_collector()

    st.title("Monitoramento em tempo real — ESP32-S3")
    st.caption("UrbanSound8K · Sirene = classe original `siren` · Sons_Urbanos = demais classes")

    statuses, events, summaries = read_runtime_data(pd)
    known_devices = sorted(set(statuses.device_id.tolist() if not statuses.empty else []) | set(events.device_id.tolist() if not events.empty else []) | set(summaries.device_id.dropna().tolist() if not summaries.empty else []))
    usb_devices = discover_usb_devices()

    with st.sidebar:
        st.header("Controle da rodada")
        transport_name = "USB" if TRANSPORT in {"usb", "serial"} else "MQTT"
        if READ_ONLY:
            st.markdown('<span class="status-pill status-ok">● acompanhamento SQLite</span>', unsafe_allow_html=True)
            st.caption("A porta USB está reservada pelo executor dos testes; esta tela acompanha os eventos gravados.")
        elif TRANSPORT in {"usb", "serial"}:
            usb_port = usb_collector.connected_port()
            if usb_port:
                st.markdown(f'<span class="status-pill status-ok">● USB serial conectado</span>', unsafe_allow_html=True)
                st.caption(f"Porta: `{usb_port}` · transporte ativo: USB CDC")
            else:
                st.markdown(f'<span class="status-pill status-warn">● USB serial indisponível</span>', unsafe_allow_html=True)
                st.caption("Conecte a ESP32-S3 e recarregue a página.")
        else:
            mqtt_ok = broker_reachable()
            if mqtt_ok:
                st.markdown(f'<span class="status-pill status-ok">● MQTT acessível</span>', unsafe_allow_html=True)
            else:
                st.markdown(f'<span class="status-pill status-warn">● MQTT indisponível</span>', unsafe_allow_html=True)
            st.caption(f"Broker: `{MQTT_HOST}:{MQTT_PORT}` · transporte ativo: MQTT")
        st.subheader("Identificação automática")
        if usb_devices:
            for usb in usb_devices:
                st.success(f"USB conectado: `{usb['device']}`")
                st.caption(f"{usb['description']} · série {usb['serial_number']}")
        else:
            st.caption("Nenhuma ESP32-S3 foi encontrada por USB neste computador.")

        if len(known_devices) == 1:
            target_device = known_devices[0]
            st.success(f"ID do dispositivo identificado: `{target_device}`")
        elif len(known_devices) > 1:
            target_device = st.selectbox("ESP32-S3 identificada", known_devices)
        else:
            target_device = ""
            st.warning(f"Aguardando o anúncio `/status` da ESP32 via {transport_name}.")

        with st.expander("Fallback avançado: informar ID manual"):
            manual_device = st.text_input("ID do dispositivo", placeholder="esp32-xxxxxxxxxxxx", help="Use somente como fallback se a identificação automática não estiver disponível.")
            if manual_device.strip():
                target_device = manual_device.strip()
        if not known_devices and usb_devices:
            st.caption(f"A placa está conectada por USB, mas ainda não informou o ID via {transport_name}.")
        if TRANSPORT in {"usb", "serial"} and st.button("Iniciar ou retomar", disabled=not usb_collector.connected_port() or READ_ONLY):
            try:
                usb_collector.send({"command": "start_run", "run_id": "dashboard"})
                st.success("Comando enviado para iniciar ou retomar a captura.")
            except Exception as exc:
                st.error(f"Falha ao iniciar a captura: {exc}")
        if st.button("Encerrar teste", type="primary", use_container_width=True, disabled=not target_device or READ_ONLY):
            try:
                publish_finish(target_device)
                st.success(f"finish_run enviado para {target_device}")
            except Exception as exc:
                st.error(f"Falha ao enviar finish_run: {exc}")
        st.divider()
        st.markdown("**Atualização automática**")
        st.caption("A tela consulta o SQLite a cada 2 segundos. Eventos sem confirmação humana não entram na acurácia.")
        if known_devices:
            st.markdown("**Dispositivos identificados automaticamente**")
            st.write("\n".join(f"• `{device}`" for device in known_devices))

    @st.fragment(run_every="2s")
    def live_view():
        statuses_now, events_now, summaries_now = read_runtime_data(pd)
        latest_status = statuses_now.iloc[0] if not statuses_now.empty else None
        if latest_status is None:
            st.info(f"Aguardando o status da ESP32-S3. O layout abaixo está pronto para receber eventos {transport_name}.")
        else:
            status_payload = json_object(latest_status.payload)
            state = status_payload.get("state", "desconhecido")
            engine = "pronto" if status_payload.get("engine_ready") else "não confirmado"
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("ESP32-S3", state)
            s2.metric("Modelo ativo", status_payload.get("model_id", "—"))
            s3.metric("Engine", engine)
            s4.metric("Último status", local_time(latest_status.received_at)[11:])
            st.caption(f"Dispositivo `{latest_status.device_id}` · abordagem `{latest_status.approach}` · MFCC {status_payload.get('feature_shape', '20x199x1')}")

        cnn, autoencoder = st.columns(2, gap="large")
        with cnn:
            render_model_panel(st, pd, "CNN — classificação", "cnn", events_now[events_now.approach == "cnn"].copy())
        with autoencoder:
            render_model_panel(st, pd, "Autoencoder — detecção", "autoencoder", events_now[events_now.approach == "autoencoder"].copy())

        st.divider()
        for approach, title in (("cnn", "CNN"), ("autoencoder", "Autoencoder")):
            model_events = events_now[events_now.approach == approach].copy()
            metrics = confirmed_metrics(model_events)
            if metrics:
                st.markdown(f"#### Métricas confirmadas — {title}")
                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Acurácia", f"{metrics['accuracy']:.3f}")
                m2.metric("Precisão", "N/D" if metrics["precision"] is None else f"{metrics['precision']:.3f}")
                m3.metric("Sensibilidade", "N/D" if metrics["sensitivity"] is None else f"{metrics['sensitivity']:.3f}")
                m4.metric("Especificidade", "N/D" if metrics["specificity"] is None else f"{metrics['specificity']:.3f}")
                m5.metric("F1", "N/D" if metrics["f1"] is None else f"{metrics['f1']:.3f}")

        render_confirmation_queue(st, pd, events_now)
        st.divider()
        render_hardware_summary(st, pd, summaries_now, events_now)

    live_view()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--collector", action="store_true")
    args = parser.parse_args()
    if args.collector:
        start_collector()
        while True: time.sleep(60)
    else:
        run_ui()
