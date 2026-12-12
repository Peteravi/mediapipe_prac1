from __future__ import annotations

import os
import json
import cv2
import mediapipe as mp
from datetime import datetime
import argparse

import utils.transport
import utils.session
# Lista de categorías válidas
CATEGORIAS_VALIDAS = [
    #  LETRAS COMPLETAS A-Z 
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
    'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
    
    # Configuraciones manuales (sin cambios)
    'Configuración manual 1', 'Configuración manual 2', 'Configuración manual 3',
    'Configuración manual 4', 'Configuración manual 5', 'Configuración manual 6',
    'Configuración manual 7', 'Configuración manual 8', 'Configuración manual 9',
    
    # Categorías temáticas (sin cambios)
    'Frases comunes', 'Frutas', 'Ciudades del Ecuador', 'Continentes', 
    'Paises', 'Provincias del Ecuador', 'Regiones', 
    'Asociaciones de Personas Sordas', 'Organizaciones Gubernamentales y Públicas',
    'Meses del año', 'Personajes importantes',
    
    # Legacy (sin cambios)
    'alfabetico', 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm',
    'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'y', 'z',
    'animales', 'config_manual', 'dias_semana', 'frases_comunes', 
    'frases_coloquiales', 'geografia', 'ciudades_ecuador', 'continentes',
    'paises', 'provincias_ecuador', 'regiones', 'instituciones', 
    'asoc_sordos', 'org_internacionales', 'org_gubernamentales', 
    'meses', 'numeros', 'personajes'
]

# Índices faciales (del código original) - SIN CAMBIOS
LEFTEYEINDICES = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHTEYEINDICES = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
LEFTBROWINDICES = [46, 70, 63, 105, 66, 107, 55, 65, 52, 53]
RIGHTBROWINDICES = [276, 283, 282, 295, 285, 342, 191, 336, 296, 334]
LIPSINDICES = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 42, 183, 78, 95, 88, 178, 87, 14, 317, 402]
FACE92INDICES = LEFTEYEINDICES + RIGHTEYEINDICES + LEFTBROWINDICES + RIGHTBROWINDICES + LIPSINDICES

def filtralandmarksnocero(lm, epsilon=1e-6):
    """Elimina puntos con coordenadas 0 o cercanas a 0"""
    return [pt for pt in lm if pt and not (abs(pt.get('x', 0)) < epsilon and
                                           abs(pt.get('y', 0)) < epsilon and
                                           abs(pt.get('z', 0)) < epsilon)]

def lmlisttodict(landmarks):
    """Convierte lista de landmarks de MediaPipe a lista de diccionarios normalizados"""
    if not landmarks:
        return []
    return [{'x': float(lm.x), 'y': float(lm.y), 'z': float(getattr(lm, 'z', 0.0))}
            for lm in landmarks]

def selectface92landmarks(fullfacelandmarks):
    """Selecciona EXACTAMENTE 92 landmarks faciales únicos"""
    if not fullfacelandmarks or len(fullfacelandmarks) < 468:
        return []
    
    selected = []
    for idx in FACE92INDICES:
        if idx < len(fullfacelandmarks):
            selected.append(fullfacelandmarks[idx])
    return selected[:92]

def has_any_hand(results):
    """Verifica si hay al menos una mano detectada"""
    return (results.left_hand_landmarks is not None or 
            results.right_hand_landmarks is not None)

# Configuración de argumentos
parser = argparse.ArgumentParser(description='Procesar videos con landmarks por categoría')
parser.add_argument('--categoria', '-c', choices=CATEGORIAS_VALIDAS,
                    help='Categoría manual (opcional si videos están en subcarpetas)')
parser.add_argument('--videosfolder', '-v', default='vids',
                    help='Carpeta de videos (default: vids)')
parser.add_argument('--outputfolder', '-o', default='landmarks',
                    help='Carpeta base de salida (default: landmarks)')
args = parser.parse_args()

categoria_manual = args.categoria
videosfolder = args.videosfolder
base_outputfolder = args.outputfolder

# VALIDACIÓN: Verificar que carpeta de videos existe
if not os.path.exists(videosfolder):
    print(f"❌ ERROR: Carpeta de videos '{videosfolder}' no existe")
    exit(1)

# Configurar MediaPipe
mp_holistic = mp.solutions.holistic
holistic = mp_holistic.Holistic(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    enable_segmentation=False,
    refine_face_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# MOSTRAR TODAS LAS CATEGORÍAS DISPONIBLES
print("📂 Categorías detectadas automáticamente:")
print(f"   {'✅' if categoria_manual else '🔍'} Manual: {categoria_manual or 'AUTO (por carpeta)'}")
print(f"   📋 Todas las válidas ({len(CATEGORIAS_VALIDAS)}):")
for cat in sorted(CATEGORIAS_VALIDAS):
    print(f"      • {cat}")
print()

total_procesados = 0
for root, dirs, files in os.walk(videosfolder):
    # Detectar categoría por nombre de carpeta (NIVEL 1)
    relative_path = os.path.relpath(root, videosfolder)
    if relative_path == '.':
        categoria_detectada = None
    else:
        categoria_detectada = os.path.basename(root)
    
    # ✅ DETECTA TODAS LAS CATEGORÍAS VÁLIDAS AUTOMÁTICAMENTE
    for filename in files:
        if not filename.lower().endswith(('.mp4', '.mov', '.avi', '.mkv', '.webm')):
            continue
            
        videopath = os.path.join(root, filename)
        namenoext = os.path.splitext(filename)[0]
        
        # LÓGICA DE CATEGORÍA: manual > carpeta > skip
        if categoria_manual:
            categoria_final = categoria_manual
            print(f"   🔧 Usando categoría MANUAL: {categoria_final}")
        elif categoria_detectada and categoria_detectada in CATEGORIAS_VALIDAS:
            categoria_final = categoria_detectada
            print(f"   📁 Detectada por carpeta: {categoria_final}")
        else:
            print(f"⚠️  Saltando {filename}: '{categoria_detectada}' no está en CATEGORIAS_VALIDAS")
            continue
        
        print(f"🎥 Procesando: {filename} → {categoria_final}")
        
        # Crear carpeta específica de la categoría
        categoriacarpeta = os.path.join(base_outputfolder, categoria_final)
        os.makedirs(categoriacarpeta, exist_ok=True)
        
        # 🆕 PASO 1: ESCANEAR DESDE EL PRINCIPIO - Primer frame con mano
        print(f"   🔍 Escaneando INICIO → primer frame con mano...")
        cap = cv2.VideoCapture(videopath)
        fps_native = cap.get(cv2.CAP_PROP_FPS) or 30.0
        first_frame_with_hand = None
        
        frameindex = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(image)
            
            if has_any_hand(results):
                first_frame_with_hand = frameindex
                print(f"   ✅ Primer frame con mano: {first_frame_with_hand}")
                break
            frameindex += 1
        cap.release()
        
        if first_frame_with_hand is None:
            print(f"   ❌ NO SE ENCONTRÓ NINGUNA MANO en {filename}")
            continue
        
        # 🆕 PASO 2: ESCANEAR DESDE EL FINAL - Último frame con mano
        print(f"   🔍 Escaneando FINAL → último frame con mano...")
        cap = cv2.VideoCapture(videopath)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        last_frame_with_hand = None
        
        frameindex = total_frames - 1
        cap.set(cv2.CAP_PROP_POS_FRAMES, frameindex)
        ret, frame = cap.read()
        if ret:
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(image)
            if has_any_hand(results):
                last_frame_with_hand = frameindex
        
        # Si no en el último, buscar hacia atrás
        while frameindex > first_frame_with_hand:
            frameindex -= 1
            cap.set(cv2.CAP_PROP_POS_FRAMES, frameindex)
            ret, frame = cap.read()
            if not ret:
                break
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(image)
            
            if has_any_hand(results):
                last_frame_with_hand = frameindex
                print(f"   ✅ Último frame con mano: {last_frame_with_hand}")
                break
        
        cap.release()
        
        if last_frame_with_hand is None:
            print(f"   ❌ ERROR: No se encontró último frame con mano")
            continue
        
        # 🆕 PASO 3: PROCESAR SOLO RANGO [first_frame_with_hand : last_frame_with_hand + 1]
        print(f"   ✂️  Procesando frames [{first_frame_with_hand}:{last_frame_with_hand + 1}]")
        cap = cv2.VideoCapture(videopath)
        cap.set(cv2.CAP_PROP_POS_FRAMES, first_frame_with_hand)
        
        dataframes = []
        current_frame = first_frame_with_hand
        
        while current_frame <= last_frame_with_hand:
            ret, frame = cap.read()
            if not ret:
                break
                
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(image)
            
            poselm = lmlisttodict(results.pose_landmarks.landmark) if results.pose_landmarks else []
            fullfacelm = lmlisttodict(results.face_landmarks.landmark) if results.face_landmarks else []
            lefthandlm = lmlisttodict(results.left_hand_landmarks.landmark) if results.left_hand_landmarks else []
            righthandlm = lmlisttodict(results.right_hand_landmarks.landmark) if results.right_hand_landmarks else []
            
            face92lm = selectface92landmarks(fullfacelm)
            
            framedict = {
                'frameindex': current_frame,
                'landmarks': {
                    'pose_landmarks': filtralandmarksnocero(poselm),
                    'face_landmarks': filtralandmarksnocero(face92lm),
                    'left_hand_landmarks': filtralandmarksnocero(lefthandlm),
                    'right_hand_landmarks': filtralandmarksnocero(righthandlm)
                }
            }
            dataframes.append(framedict)
            current_frame += 1
        
        cap.release()
        
        # JSON con categoría detectada y rango procesado
        outputjson = {
            'meta': {
                'frames': len(dataframes),
                'first_frame_with_hand': first_frame_with_hand,
                'last_frame_with_hand': last_frame_with_hand,
                'total_frames_video': total_frames,
                'generated_at': datetime.now().isoformat(),
                'categoriaslug': categoria_final,
                'categorianombre': categoria_final.upper(),
                'fps_native': fps_native,
                'source_folder': relative_path
            },
            'data': dataframes
        }
        
        outpath = os.path.join(categoriacarpeta, f"{namenoext}.json")
        with open(outpath, 'w', encoding='utf-8') as f:
            json.dump(outputjson, f, ensure_ascii=False, indent=2)
            
        print(f"✅ {namenoext}.json → {categoria_final}/ [{len(dataframes)} frames, {first_frame_with_hand}-{last_frame_with_hand}]")
        total_procesados += 1

print(f"\n🎉 ¡COMPLETADO! {total_procesados} videos procesados de TODAS las categorías válidas.")
holistic.close()
