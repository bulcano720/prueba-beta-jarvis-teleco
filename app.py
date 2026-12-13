import re
import time
import base64
import hashlib
import asyncio
from datetime import datetime
import streamlit as st
import pandas as pd
import edge_tts
from groq import Groq
from jarvis_core import CATALOGO_AGENTES, enrutar_intencion, ejecutar_agente

# ==============================================================================
# CONFIGURACIÓN DE PÁGINA Y AVATARES PERSONALIZADOS (SVG ANIMADO + OPERADOR)
# ==============================================================================
st.set_page_config(page_title="JARVIS | Núcleo PDS 01N25", page_icon="🔵", layout="wide")

# SVG animado: Mini-orbe pulsante idéntico al núcleo superior de JARVIS
SVG_ORBE_JARVIS = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" width="100" height="100">
  <defs>
    <radialGradient id="jarvisGrad" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#e0f2fe"/>
      <stop offset="35%" stop-color="#00f2fe"/>
      <stop offset="75%" stop-color="#0284c7"/>
      <stop offset="100%" stop-color="#090d16"/>
    </radialGradient>
  </defs>
  <circle cx="50" cy="50" r="46" fill="#090d16"/>
  <circle cx="50" cy="50" r="34" fill="none" stroke="#00f2fe" stroke-width="2" opacity="0.6">
    <animate attributeName="r" values="30;44;30" dur="2s" repeatCount="indefinite"/>
    <animate attributeName="opacity" values="0.8;0.1;0.8" dur="2s" repeatCount="indefinite"/>
  </circle>
  <circle cx="50" cy="50" r="30" fill="url(#jarvisGrad)">
    <animate attributeName="r" values="27;33;27" dur="2s" repeatCount="indefinite"/>
  </circle>
</svg>
""".strip()

# SVG amigable: Operador / Ingeniero con diadema de telecomunicaciones
SVG_OPERADOR = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" width="100" height="100">
  <rect width="100" height="100" rx="50" fill="#0f172a"/>
  <circle cx="50" cy="50" r="46" fill="none" stroke="#38bdf8" stroke-width="2.5" opacity="0.7"/>
  <!-- Arco de diadema -->
  <path d="M26 50 A24 24 0 0 1 74 50" fill="none" stroke="#38bdf8" stroke-width="4" stroke-linecap="round"/>
  <!-- Auriculares -->
  <rect x="20" y="44" width="8" height="16" rx="4" fill="#00f2fe"/>
  <rect x="72" y="44" width="8" height="16" rx="4" fill="#00f2fe"/>
  <!-- Cabeza y hombros amigables -->
  <circle cx="50" cy="45" r="13" fill="#e2e8f0"/>
  <path d="M30 78 C30 64, 70 64, 70 78" fill="#38bdf8"/>
  <!-- Micrófono de diadema -->
  <path d="M74 56 Q68 66 56 64" fill="none" stroke="#00f2fe" stroke-width="2.5" stroke-linecap="round"/>
</svg>
""".strip()

AVATAR_JARVIS = "data:image/svg+xml;base64," + base64.b64encode(SVG_ORBE_JARVIS.encode("utf-8")).decode("utf-8")
AVATAR_USUARIO = "data:image/svg+xml;base64," + base64.b64encode(SVG_OPERADOR.encode("utf-8")).decode("utf-8")

if "mensajes" not in st.session_state:
    st.session_state.mensajes = []
if "bitacora" not in st.session_state:
    st.session_state.bitacora = []
if "ultimo_audio_hash" not in st.session_state:
    st.session_state.ultimo_audio_hash = None
if "audio_respuesta_bytes" not in st.session_state:
    st.session_state.audio_respuesta_bytes = None

client = Groq(api_key=st.secrets["GROQ_API_KEY"])

# ==============================================================================
# BARRA LATERAL: CONTROL DE CAPAS, SELECTOR DE AGENTE Y SIMULACIÓN DE RUIDO
# ==============================================================================
with st.sidebar:
    st.title("⚙️ Núcleo JARVIS")
    st.caption("PDS 01N25 (8339845) | F.U. San Mateo")
    st.divider()

    modo_enrutamiento = st.radio(
        "Modo de Orquestación (Capa 2):",
        ["Automático (Orquestador JARVIS)", "Selección Manual de Agente"]
    )

    agente_manual = None
    if modo_enrutamiento == "Selección Manual de Agente":
        agente_manual = st.selectbox("Agente Especializado (Capa 3):", list(CATALOGO_AGENTES.keys()))

    st.divider()
    st.subheader("🎛️ Parámetros de Señal (Capa 1)")
    fs_input = st.number_input("Frecuencia de muestreo fs (Hz):", min_value=100.0, max_value=48000.0, value=1000.0, step=100.0)
    f0_input = st.number_input("Frecuencia señal f0 (Hz) [AG-02]:", min_value=10.0, max_value=24000.0, value=120.0, step=10.0)
    fc_input = st.number_input("Frecuencia corte fc (Hz) [AG-03]:", min_value=10.0, max_value=24000.0, value=150.0, step=10.0)
    orden_input = st.slider("Orden del filtro [AG-03]:", min_value=1, max_value=10, value=4)

    st.divider()
    simular_ruido = st.checkbox("⚠️ Simular señal degradada / bajo SNR", value=False)
    voz_seleccionada = st.selectbox(
        "Voz de síntesis (edge-tts):",
        ["es-CO-GonzaloNeural", "es-CO-SalomeNeural", "es-MX-JorgeNeural"]
    )

    if st.button("🗑️ Limpiar historial de consola"):
        st.session_state.mensajes = []
        st.session_state.audio_respuesta_bytes = None
        st.rerun()

# ==============================================================================
# FUNCIÓN AUXILIAR: SÍNTESIS DE VOZ (TEXT-TO-SPEECH)
# ==============================================================================
async def generar_audio_tts_bytes(texto: str, voz: str, ruta: str = "salida_jarvis.mp3") -> bytes:
    texto_limpio = re.sub(r"\\text\{([^}]*)\}", r"\1", texto)
    texto_limpio = texto_limpio.replace("*", "").replace("#", "").replace("`", "").replace("$", "").replace("\\", "")
    comunicador = edge_tts.Communicate(texto_limpio, voz)
    await comunicador.save(ruta)
    with open(ruta, "rb") as f:
        return f.read()

def registrar_evento(canal: str, agente: str, estado: str, latencia_ms: float, detalle: str):
    st.session_state.bitacora.append({
        "Timestamp": datetime.now().strftime("%H:%M:%S"),
        "Canal Ingesta": canal,
        "Agente Enrutado": agente,
        "Estado": estado,
        "Latencia Total (ms)": round(latencia_ms, 1),
        "Detalle / Traza": detalle[:80]
    })

# ==============================================================================
# ENCABEZADO VISUAL Y ESTILOS PERSONALIZADOS DEL CHAT JARVIS
# ==============================================================================
st.markdown("""
<style>
.jarvis-container { display: flex; flex-direction: column; align-items: center; margin-bottom: 10px; }
.jarvis-orb {
    width: 110px; height: 110px; border-radius: 50%;
    background: radial-gradient(circle, #00f2fe 0%, #0284c7 50%, #090d16 85%);
    box-shadow: 0 0 25px #00f2fe, inset 0 0 18px #e0f2fe;
    animation: pulse-orb 2.2s infinite ease-in-out;
}
@keyframes pulse-orb {
    0% { transform: scale(0.94); box-shadow: 0 0 15px #00f2fe; }
    50% { transform: scale(1.06); box-shadow: 0 0 40px #00f2fe, 0 0 65px #38bdf8; }
    100% { transform: scale(0.94); box-shadow: 0 0 15px #00f2fe; }
}
/* Estilizar las burbujas de chat y los avatares */
[data-testid="stChatMessage"] {
    background-color: rgba(15, 23, 42, 0.65);
    border: 1px solid rgba(56, 189, 248, 0.25);
    border-radius: 14px;
    padding: 14px 18px;
    margin-bottom: 10px;
}
[data-testid="stChatMessageAvatarUser"] img,
[data-testid="stChatMessageAvatarAssistant"] img {
    border-radius: 50% !important;
    box-shadow: 0 0 12px rgba(0, 242, 254, 0.65);
    width: 38px !important;
    height: 38px !important;
}
</style>
<div class="jarvis-container">
    <div class="jarvis-orb"></div>
    <h3 style="color: #38bdf8; margin-top: 12px; margin-bottom: 0;">J.A.R.V.I.S. — CENTRAL DE PROCESAMIENTO DIGITAL DE SEÑALES</h3>
    <p style="color: #94a3b8; font-size: 0.9rem;">Núcleo Orquestador Multiagente | Voz + Texto + Telemetría DSP</p>
</div>
""", unsafe_allow_html=True)

tab_consola, tab_catalogo, tab_metricas = st.tabs([
    "🎙️ Consola de Operaciones (Voz y Texto)",
    "📋 Catálogo de Agentes (Capa 3)",
    "📊 Observabilidad y Métricas (Capa 4)"
])

# ==============================================================================
# PESTAÑA 1: CONSOLA DE INTERACCIÓN DUAL
# ==============================================================================
with tab_consola:
    col_voz, col_texto = st.columns([1, 2])
    with col_voz:
        audio_in = st.audio_input("Entrada de Voz (Micrófono)")
    with col_texto:
        texto_in = st.chat_input("Escribe tu consulta (ej. 'Calcula el espectro FFT' o 'Diseña un filtro pasa bajas')...")

    entrada_procesada = None
    canal_usado = None
    t_inicio = time.perf_counter()

    if audio_in is not None:
        bytes_audio = audio_in.getvalue()
        hash_actual = hashlib.md5(bytes_audio).hexdigest()
        if hash_actual != st.session_state.ultimo_audio_hash:
            st.session_state.ultimo_audio_hash = hash_actual
            canal_usado = "Voz (WAV -> Whisper)"
            with st.spinner("Capa 1: Muestreando y transcribiendo señal de voz..."):
                transcripcion = client.audio.transcriptions.create(
                    file=("voz_usuario.wav", bytes_audio),
                    model="whisper-large-v3-turbo",
                    language="es"
                )
                entrada_procesada = transcripcion.text.strip()
    elif texto_in:
        canal_usado = "Texto (Consola)"
        entrada_procesada = texto_in.strip()

    if entrada_procesada:
        if simular_ruido or len(entrada_procesada) < 3:
            latencia = (time.perf_counter() - t_inicio) * 1000
            msg_error = (
                "⚠️ [CAPA 1 - ALERTA DE INTEGRIDAD DE SEÑAL]: Relación Señal-Ruido (SNR) por debajo del umbral operativo "
                "o trama incompleta. Por favor repita la instrucción con mayor claridad."
            )
            st.session_state.mensajes.append({"role": "user", "content": entrada_procesada})
            st.session_state.mensajes.append({
                "role": "assistant", "content": msg_error,
                "agente": "Capa 1: Filtro de Acondicionamiento", "estado": "RECHAZADO_BAJO_SNR"
            })
            registrar_evento(canal_usado, "Capa 1 (Filtro)", "ERROR_SNR", latencia, entrada_procesada)
            st.session_state.audio_respuesta_bytes = asyncio.run(
                generar_audio_tts_bytes("Alerta en capa de ingesta. Señal degradada o con bajo SNR. Repita la consulta.", voz_seleccionada)
            )
        else:
            st.session_state.mensajes.append({"role": "user", "content": entrada_procesada})
            with st.spinner("Capa 2 y 3: Enrutando y procesando en agente especializado..."):
                if modo_enrutamiento == "Automático (Orquestador JARVIS)":
                    agente_destino = enrutar_intencion(client, entrada_procesada)
                else:
                    agente_destino = agente_manual

                params = {"fs": fs_input, "f0": f0_input, "fc": fc_input, "orden": orden_input}
                resultado = ejecutar_agente(client, agente_destino, entrada_procesada, params)

                st.session_state.audio_respuesta_bytes = asyncio.run(
                    generar_audio_tts_bytes(resultado["respuesta"], voz_seleccionada)
                )
                latencia_total = (time.perf_counter() - t_inicio) * 1000

                st.session_state.mensajes.append({
                    "role": "assistant",
                    "content": resultado["respuesta"],
                    "agente": resultado["agente"],
                    "estado": resultado["estado"],
                    "grafica": resultado["grafica"]
                })
                registrar_evento(canal_usado, resultado["agente"], resultado["estado"], latencia_total, entrada_procesada)

    if st.session_state.audio_respuesta_bytes:
        st.audio(st.session_state.audio_respuesta_bytes, format="audio/mp3", autoplay=True)
        st.session_state.audio_respuesta_bytes = None

    # Renderizar historial con los avatares personalizados (Operador y Orbe Pulsante JARVIS)
    for msg in st.session_state.mensajes:
        avatar_actual = AVATAR_USUARIO if msg["role"] == "user" else AVATAR_JARVIS
        with st.chat_message(msg["role"], avatar=avatar_actual):
            if "agente" in msg:
                st.caption(f"Módulo activo: **{msg['agente']}** | Estado: `{msg['estado']}`")
            st.write(msg["content"])
            if msg.get("grafica"):
                g = msg["grafica"]
                df_plot = pd.DataFrame({"Frecuencia (Hz)": g["x"], "Magnitud": g["y"]}).set_index("Frecuencia (Hz)")
                st.line_chart(df_plot)

# ==============================================================================
# PESTAÑA 2: CATÁLOGO E INVENTARIO DE AGENTES (ENTREGABLE 2)
# ==============================================================================
with tab_catalogo:
    st.subheader("Inventario Estandarizado de Agentes Integrados en JARVIS")
    st.write("Cada agente desarrollado durante el ciclo opera bajo un contrato común de entrada, procesamiento DSP y salida trazable.")
    df_catalogo = pd.DataFrame.from_dict(CATALOGO_AGENTES, orient="index")
    st.dataframe(df_catalogo, use_container_width=True)

# ==============================================================================
# PESTAÑA 3: OBSERVABILIDAD Y MÉTRICAS EN VIVO (CAPA 4 Y ENTREGABLE 5)
# ==============================================================================
with tab_metricas:
    st.subheader("Bitácora de Ejecución y Latencias del Sistema")
    if st.session_state.bitacora:
        df_logs = pd.DataFrame(st.session_state.bitacora)
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Peticiones", len(df_logs))
        col2.metric("Latencia Promedio", f"{df_logs['Latencia Total (ms)'].mean():.1f} ms")
        tasa_exito = (df_logs["Estado"] == "OK").mean() * 100
        col3.metric("Tasa de Éxito", f"{tasa_exito:.0f}%")

        st.dataframe(df_logs, use_container_width=True)
        csv_bytes = df_logs.to_csv(index=False).encode("utf-8")
        st.download_button(
            "📥 Descargar Bitácora CSV (Para Informe de Pruebas)",
            data=csv_bytes,
            file_name="metricas_jarvis_pds.csv",
            mime="text/csv"
        )
    else:
        st.info("Aún no hay ejecuciones registradas en esta sesión. Realiza una consulta por voz o texto para generar trazabilidad.")
