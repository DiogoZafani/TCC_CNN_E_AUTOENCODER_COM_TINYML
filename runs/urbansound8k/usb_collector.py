"""One reconnecting USB reader shared by all Streamlit sessions in this process."""
import json
import logging
import threading
import time

log = logging.getLogger(__name__)
_lock = threading.Lock()
_thread = None
_serial = None
_port = None


def start(select_port, ingest):
    global _thread
    with _lock:
        if _thread is not None and _thread.is_alive():
            return
        _thread = threading.Thread(target=_run, args=(select_port, ingest),
                                   name="urbansound8k-usb-reader", daemon=True)
        _thread.start()


def _run(select_port, ingest):
    global _serial, _port
    import serial
    while True:
        connection = None
        try:
            port = select_port()
            if not port:
                time.sleep(2)
                continue
            connection = serial.Serial()
            connection.port = port
            connection.baudrate = 115200
            connection.timeout = 0.5
            connection.dtr = False
            connection.rts = False
            connection.open()
            with _lock:
                _serial, _port = connection, port
            connection.write(b'{"command":"status"}\n')
            while True:
                line = connection.readline().decode("utf-8", "replace").strip()
                if not line.startswith("{"):
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                kind = payload.get("type")
                topic_kind = {"event": "event", "status": "status", "finish_summary": "summary"}.get(kind)
                if topic_kind:
                    try:
                        ingest(f"urbansound8k/{payload.get('device_id', 'usb-esp32')}/{topic_kind}", line)
                    except Exception:
                        log.exception("Falha ao salvar evento USB; o leitor continuará ativo")
        except Exception:
            log.exception("Conexão USB indisponível; tentando novamente")
        finally:
            with _lock:
                if _serial is connection:
                    _serial, _port = None, None
                if connection is not None:
                    connection.close()
        time.sleep(2)


def connected_port():
    with _lock:
        return _port if _serial is not None and _serial.is_open else None


def send(payload):
    with _lock:
        if _serial is None or not _serial.is_open:
            raise RuntimeError("porta USB da ESP32-S3 não está disponível")
        _serial.write((json.dumps(payload) + "\n").encode("utf-8"))
