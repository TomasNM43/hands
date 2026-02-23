import cv2
import mediapipe as mp
import numpy as np
import pyaudio
import wave
import os
import urllib.request

# --- 1. CONFIGURACIÓN DE AUDIO Y VARIABLES GLOBALES ---
ARCHIVO_AUDIO = 'amigo.wav'

if not os.path.exists(ARCHIVO_AUDIO):
    print(f"ERROR: No se encontró '{ARCHIVO_AUDIO}'.")
    exit()

wf = wave.open(ARCHIVO_AUDIO, 'rb')
CHANNELS = wf.getnchannels()
RATE = wf.getframerate()
CHUNK = 2048

eq_niveles = {
    'bass': 1.0,  
    'mid': 1.0,   
    'treble': 1.0,
    'vol': 0.5    # Volumen capado a 0.5
}

onda_visual = np.zeros(CHUNK)

# --- 2. MOTOR DE AUDIO EN TIEMPO REAL (FFT) ---
def procesar_audio_callback(in_data, frame_count, time_info, status):
    global onda_visual
    
    data = wf.readframes(frame_count)
    if len(data) < frame_count * wf.getsampwidth() * CHANNELS:
        wf.rewind()
        data += wf.readframes(frame_count - (len(data) // (wf.getsampwidth() * CHANNELS)))

    audio_data = np.frombuffer(data, dtype=np.int16).reshape(-1, CHANNELS)
    out_data = np.zeros_like(audio_data, dtype=np.float32)

    for c in range(CHANNELS):
        fft_data = np.fft.rfft(audio_data[:, c])
        
        fft_data[0:15] *= eq_niveles['bass']
        fft_data[15:190] *= eq_niveles['mid']
        fft_data[190:] *= eq_niveles['treble']
        
        out_data[:, c] = np.fft.irfft(fft_data)

    out_data *= eq_niveles['vol']
    
    out_data = np.clip(out_data, -32768, 32767).astype(np.int16)
    onda_visual = out_data[:, 0]
    
    return (out_data.tobytes(), pyaudio.paContinue)

p = pyaudio.PyAudio()
stream = p.open(format=p.get_format_from_width(wf.getsampwidth()),
                channels=CHANNELS, rate=RATE, output=True,
                frames_per_buffer=CHUNK, stream_callback=procesar_audio_callback)
stream.start_stream()

# --- 3. CONFIGURACIÓN DE MEDIAPIPE ---
ruta_modelo = 'hand_landmarker.task'
if not os.path.exists(ruta_modelo):
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    urllib.request.urlretrieve(url, ruta_modelo)

opciones = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=ruta_modelo),
    running_mode=mp.tasks.vision.RunningMode.VIDEO, num_hands=1
)

# --- 4. BUCLE VISUAL PRINCIPAL (REALIDAD AUMENTADA) ---
with mp.tasks.vision.HandLandmarker.create_from_options(opciones) as manos_modelo:
    captura = cv2.VideoCapture(0)
    timestamp_ms = 0
    
    # Nombres de etiquetas para mostrar en pantalla
    etiquetas = {'bass': 'Bajos', 'mid': 'Medios', 'treble': 'Altos', 'vol': 'Vol'}
    # Puntos de referencia de Mediapipe para cada dedo
    puntos_dedos = {'bass': 8, 'mid': 12, 'treble': 16, 'vol': 20}

    while captura.isOpened():
        exito, fotograma = captura.read()
        if not exito: break

        fotograma = cv2.flip(fotograma, 1)
        h, w = fotograma.shape[:2]
        
        fotograma_rgb = cv2.cvtColor(fotograma, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=fotograma_rgb)

        timestamp_ms += 33
        resultados = manos_modelo.detect_for_video(mp_image, timestamp_ms)

        # --- A. LECTURA DE DEDOS Y TEXTOS FLOTANTES ---
        if resultados.hand_landmarks:
            landmarks = resultados.hand_landmarks[0]
            
            for clave, punto_idx in puntos_dedos.items():
                pos_y = landmarks[punto_idx].y
                # Coordenadas exactas (X, Y) del dedo actual
                cx = int(landmarks[punto_idx].x * w)
                cy = int(pos_y * h)

                # Calcular los valores según la posición Y
                if clave == 'vol':
                    multiplicador = np.interp(pos_y, [0.2, 0.8], [0.5, 0.0])
                    eq_niveles[clave] = np.clip(multiplicador, 0.0, 0.5)
                    texto_mostrar = f"{etiquetas[clave]}: {eq_niveles[clave]:.2f}"
                else:
                    multiplicador = np.interp(pos_y, [0.2, 0.8], [3.0, 0.0])
                    eq_niveles[clave] = np.clip(multiplicador, 0.0, 3.0)
                    texto_mostrar = f"{etiquetas[clave]}: {eq_niveles[clave]:.1f}x"
                
                # 1. Dibujar el punto de control en el dedo
                cv2.circle(fotograma, (cx, cy), 8, (255, 0, 255), -1)
                
                # 2. Dibujar el texto justo encima del dedo (le restamos 20 a 'cy' para que flote)
                # Sombra del texto (para que se lea bien contra la luz de tu habitación)
                cv2.putText(fotograma, texto_mostrar, (cx - 30, cy - 20), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
                # Texto principal en amarillo o cian
                cv2.putText(fotograma, texto_mostrar, (cx - 30, cy - 20), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        # --- B. DIBUJAR LA ONDA MUSICAL TRANSPARENTE ---
        # Posicionada en la parte inferior del video (al 85% de la altura)
        centro_onda_y = int(h * 0.85)
        amplitud_maxima = int(h * 0.15) 
        onda_reducida = onda_visual[::4] 
        
        x_puntos = np.linspace(0, w, len(onda_reducida))
        y_puntos = centro_onda_y - (onda_reducida / 32768.0) * amplitud_maxima
        
        puntos = np.column_stack((x_puntos, y_puntos)).astype(np.int32)
        
        # Dibujamos directamente sobre el 'fotograma' para que la onda "flote" frente a ti
        cv2.polylines(fotograma, [puntos], isClosed=False, color=(0, 255, 150), thickness=2)

        cv2.imshow('DJ Virtual AR', fotograma)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

# Cerrado seguro
stream.stop_stream()
stream.close()
p.terminate()
wf.close()
captura.release()
cv2.destroyAllWindows()