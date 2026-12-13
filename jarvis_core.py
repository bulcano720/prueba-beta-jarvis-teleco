import numpy as np
from scipy import signal
from groq import Groq

# ==============================================================================
# CATÁLOGO OFICIAL DE AGENTES INTEGRADOS (CAPA 3 - CONTRATO ESTÁNDAR)
# ==============================================================================
CATALOGO_AGENTES = {
    "AG-01: Investigador PDS": {
        "id": "AG-01",
        "nombre": "Agente Investigador Teórico y Matemático en PDS",
        "version": "2.0 (Migrado de HTML estático a LLM)",
        "dominio": "Texto / Voz -> Fundamentación teórica, ecuaciones y conceptos PDS",
        "etapas": "Normalización semántica -> Consulta LLM especializada -> Síntesis dual",
        "estado": "INTEGRADO Y VERIFICADO"
    },
    "AG-02: Analizador Espectral (FFT/Nyquist)": {
        "id": "AG-02",
        "nombre": "Agente de Análisis Espectral, Muestreo y FFT",
        "version": "2.0 (Unificado en JARVIS)",
        "dominio": "Parámetros de señal (fs, f0, SNR) -> Teorema de Nyquist, aliasing y espectro FFT",
        "etapas": "Validación de frecuencia -> Cálculo FFT/Nyquist -> Interpretación técnica",
        "estado": "INTEGRADO Y VERIFICADO"
    },
    "AG-03: Diseñador de Filtros Digitales": {
        "id": "AG-03",
        "nombre": "Agente de Diseño y Respuesta de Filtros FIR / IIR",
        "version": "2.0 (Unificado en JARVIS)",
        "dominio": "Especificaciones de corte (fc, fs, orden) -> Coeficientes Butterworth/FIR y atenuación",
        "etapas": "Acondicionamiento de parámetros -> Síntesis scipy.signal -> Diagnóstico",
        "estado": "INTEGRADO Y VERIFICADO"
    }
}

def consultar_llm_seguro(client: Groq, mensajes: list, max_tokens: int = 500, temperature: float = 0.3) -> str:
    """
    Ejecuta la petición de chat probando automáticamente los modelos activos en Groq
    y descartando modelos de audio, embeddings o incompatibles.
    """
    try:
        disponibles = [m.id for m in client.models.list().data]
    except Exception:
        disponibles = []

    # Filtrar solo modelos de lenguaje conversacional
    excluidos = ("whisper", "tts", "guard", "embed", "rerank", "vision", "audio", "safeguard")
    candidatos_api = [m for m in disponibles if not any(x in m.lower() for x in excluidos)]

    # Priorizar modelos Llama / Qwen / Gemma / GPT-OSS conocidos
    prioritarios = [
        "llama-3.3-70b-versatile",
        "meta-llama/llama-4-scout-17b-16e-instruct",
        "meta-llama/llama-4-maverick-17b-128e-instruct",
        "qwen/qwen3-32b",
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
        "llama3-70b-8192",
        "llama3-8b-8192",
        "gemma2-9b-it"
    ]
    lista_ordenada = [m for m in prioritarios if m in candidatos_api] + [
        m for m in candidatos_api if m not in prioritarios
    ]

    if not lista_ordenada:
        lista_ordenada = prioritarios

    ultimo_error = None
    for modelo in lista_ordenada:
        try:
            res = client.chat.completions.create(
                model=modelo,
                messages=mensajes,
                temperature=temperature,
                max_tokens=max_tokens
            )
            contenido = res.choices[0].message.content
            if contenido:
                return contenido.strip()
        except Exception as e:
            ultimo_error = e
            continue

    raise RuntimeError(f"Ningún modelo de chat en Groq pudo responder. Último detalle: {ultimo_error}")

# ==============================================================================
# CAPA 2: ORQUESTADOR CENTRAL (ENRUTAMIENTO DE INTENCIÓN)
# ==============================================================================
def enrutar_intencion(client: Groq, texto_entrada: str) -> str:
    """Clasifica la señal de entrada y decide qué agente especializado debe atenderla."""
    prompt_router = (
        "Eres el módulo enrutador del núcleo JARVIS para Procesamiento Digital de Señales. "
        "Clasifica la consulta del usuario en EXACTAMENTE una de estas tres claves:\n"
        "- 'AG-02: Analizador Espectral (FFT/Nyquist)' -> si habla de Fourier, FFT, frecuencia, muestreo, Nyquist, aliasing, espectro o armónicos.\n"
        "- 'AG-03: Diseñador de Filtros Digitales' -> si habla de filtros, pasa bajas, pasa altas, pasa banda, FIR, IIR, Butterworth, Chebyshev, corte o atenuación.\n"
        "- 'AG-01: Investigador PDS' -> para cualquier otra consulta teórica, definiciones, transformada Z, Laplace, cuantización o investigación general.\n"
        "Responde ÚNICAMENTE con el nombre exacto de la clave, sin texto adicional."
    )
    seleccion = consultar_llm_seguro(
        client,
        mensajes=[
            {"role": "system", "content": prompt_router},
            {"role": "user", "content": texto_entrada}
        ],
        max_tokens=45,
        temperature=0.0
    )
    for clave in CATALOGO_AGENTES:
        if clave in seleccion or seleccion in clave:
            return clave
    return "AG-01: Investigador PDS"

# ==============================================================================
# CAPA 3: EJECUCIÓN DE AGENTES ESPECIALIZADOS
# ==============================================================================
def ejecutar_agente(client: Groq, agente_key: str, consulta: str, params_extra: dict = None) -> dict:
    """
    Ejecuta el agente seleccionado bajo un contrato estándar de entrada/salida.
    """
    params_extra = params_extra or {}
    datos_grafica = None

    # --- Lógica DSP determinística de apoyo para AG-02 (Espectral) ---
    contexto_dsp = ""
    if agente_key == "AG-02: Analizador Espectral (FFT/Nyquist)":
        fs = params_extra.get("fs", 1000.0)
        f0 = params_extra.get("f0", 120.0)
        nyquist = fs / 2.0
        hay_aliasing = f0 > nyquist
        t = np.linspace(0, 0.1, int(fs * 0.1), endpoint=False)
        x = np.sin(2 * np.pi * f0 * t) + 0.3 * np.random.normal(size=len(t))
        fft_vals = np.abs(np.fft.rfft(x)) / len(x)
        freqs = np.fft.rfftfreq(len(x), 1.0 / fs)
        datos_grafica = {"tipo": "espectro", "x": freqs, "y": fft_vals, "fs": fs, "f0": f0}
        contexto_dsp = (
            f"\n[DATOS TELEMETRÍA DSP CALCULADOS]: Frecuencia de muestreo fs={fs} Hz, "
            f"Frecuencia fundamental f0={f0} Hz, Frecuencia de Nyquist={nyquist} Hz, "
            f"¿Existe Aliasing?: {'SÍ (f0 > fs/2)' if hay_aliasing else 'NO (cumple Nyquist)'}."
        )

    # --- Lógica DSP determinística de apoyo para AG-03 (Filtros) ---
    elif agente_key == "AG-03: Diseñador de Filtros Digitales":
        fs = params_extra.get("fs", 1000.0)
        fc = params_extra.get("fc", 150.0)
        orden = params_extra.get("orden", 4)
        if fc >= fs / 2.0:
            return {
                "estado": "ERROR_PARAMETRO_NYQUIST",
                "agente": agente_key,
                "respuesta": f"Error de acondicionamiento en {agente_key}: La frecuencia de corte ({fc} Hz) supera o iguala el límite de Nyquist ({fs/2} Hz). Ajuste fc < fs/2.",
                "grafica": None
            }
        b, a = signal.butter(orden, fc / (fs / 2.0), btype='low')
        w, h = signal.freqz(b, a, fs=fs)
        mag_db = 20 * np.log10(np.maximum(np.abs(h), 1e-10))
        datos_grafica = {"tipo": "filtro", "x": w, "y": mag_db, "fc": fc, "orden": orden}
        contexto_dsp = (
            f"\n[DATOS SÍNTESIS FILTRO IIR BUTTERWORTH]: Orden={orden}, fs={fs} Hz, "
            f"Frecuencia de corte fc={fc} Hz. Coeficientes b={np.round(b, 4).tolist()}, a={np.round(a, 4).tolist()}."
        )

    # --- Prompts especializados por identidad de agente ---
    perfiles = {
        "AG-01: Investigador PDS": (
            "Eres el Agente Investigador (AG-01) dentro del sistema JARVIS de la Fundación Universitaria San Mateo. "
            "Explica conceptos de Procesamiento Digital de Señales con rigor académico, claridad estructural y ejemplos prácticos."
        ),
        "AG-02: Analizador Espectral (FFT/Nyquist)": (
            "Eres el Agente Analizador Espectral (AG-02) dentro de JARVIS. Analiza frecuencias, Transformada Rápida de Fourier (FFT), "
            "teorema de muestreo de Nyquist-Shannon y fenómenos de aliasing. Integra los datos de telemetría DSP adjuntos."
        ),
        "AG-03: Diseñador de Filtros Digitales": (
            "Eres el Agente Diseñador de Filtros (AG-03) dentro de JARVIS. Explica la respuesta en frecuencia, atenuación en banda de rechazo, "
            "fase y estabilidad de filtros FIR/IIR basándote en los coeficientes calculados."
        )
    }

    texto_respuesta = consultar_llm_seguro(
        client,
        mensajes=[
            {
                "role": "system",
                "content": perfiles[agente_key] + " Mantén una respuesta concisa (máximo 2 párrafos) para que sea ágil tanto al leerla como al escucharla por voz."
            },
            {
                "role": "user",
                "content": f"Consulta del operador: {consulta}\n{contexto_dsp}"
            }
        ],
        max_tokens=500,
        temperature=0.3
    )

    return {
        "estado": "OK",
        "agente": agente_key,
        "respuesta": texto_respuesta,
        "grafica": datos_grafica
    }
