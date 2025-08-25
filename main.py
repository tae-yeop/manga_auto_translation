import os
import json
import time
import argparse
import numpy as np
import cv2
import torch

from paddleocr import PaddleOCR
from manga_ocr import MangaOcr

import openai
from google import genai

from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer


from PIL import Image, ImageDraw, ImageFont

# === 1. 환경 설정 ===
image_folder = "./images/"  # OCR할 이미지가 있는 폴더
OUTPUT_FOLDER = "./output/"  # 번역 후 결과 저장 폴더
USE_GEMINI = True  # True: Google Gemini 사용, False: OpenAI ChatGPT 사용
API_KEY_GOOGLE = ""  # Google Gemini API 키 입력
API_KEY_OPENAI = ""  # OpenAI API 키 입력
FONT_PATH = "NanumGothic.ttf"  # 한국어 폰트 (필요시 변경)


class Translator:
    def __init__(self, args):
        self.args = args
        if args.translator == "google":
            # https://aistudio.google.com/apikey에서 만들기
            # https://ai.google.dev/gemini-api/docs/quickstart?hl=ko&lang=python
            self.client = genai.Client(api_key=API_KEY_GOOGLE)

        elif args.translator == "openai":
            openai.api_key = API_KEY_OPENAI

        elif args.translator == "m2m100":
            model_name = "facebook/m2m100_418M"
            self.tokenizer = M2M100Tokenizer.from_pretrained(model_name)
            self.model = M2M100ForConditionalGeneration.from_pretrained(model_name)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model.to(device)


    def translate(self, text):
        if self.args.translator == "google":
            response = self.client.models.generate_content(
                model="gemini-2.0-flash",
                contents=f"다음 일본어 문장을 한국어로 번역해 주세요:\n{text}"
            )
            return response.text.strip()

        elif self.args.translator == "openai":
            # response = openai.chat.completions.create(
            #     model="gpt-4o-mini",
            #     messages=[{"role": "user", "content": f"다음 일본어 문장을 한국어로 번역해 주세요:\n{text}"}]
            # )
            # return response.choices[0].message.content.strip()

            response = openai.ChatCompletion.create(
            model="gpt-4",
            messages=[{"role": "system", "content": "Translate from Japanese to Korean."},
                      {"role": "user", "content": text}]
            )

            return response["choices"][0]["message"]["content"].strip()
            
            
        elif self.args.translator == "m2m100":
            self.tokenizer.src_lang = "ja"
            encoded_text = self.tokenizer(text, return_tensors="pt").to(self.args.device)
            generated_tokens = self.model.generate(**encoded_text, forced_bos_token_id=self.tokenizer.get_lang_id("ko"))
            translated_text = self.tokenizer.decode(generated_tokens[0], skip_special_tokens=True)
            return translated_text

        else:
            return None

            

class Recognizer:
    def __init__(self, args):
        # PaddleOCR Layout Analysis (텍스트 감지용)
        self.paddle_ocr = PaddleOCR(
            lang="japan",
            det_model_dir=None,
            rec_model_dir=None,
            use_angle_cls=True,
            structure_version="PP-StructureV2"
        )

        # MangaOCR Layout Analysis (텍스트 감지용)
        self.manga_ocr = MangaOcr()


    def do_paddle_ocr(self, img_path):
        result = self.paddle_ocr.ocr(img_path, cls=False)
        return result if result else []

    def do_manga_ocr(self, img_path):
        original_text = self.manga_ocr(img_path)
        return original_text


# === 3. 번역 함수 ===
def translate_text(text, translator):
    """일본어 텍스트를 한국어로 번역"""
    if not text.strip():
        return ""

    return translator.translate(text)

def process_image_with_paddleocr(img_path, recognizer, translator):
    print(f"[처리 중] {img_path} ...")
    img = cv2.imread(img_path)
    img_pil = Image.open(img_path)
    draw = ImageDraw.Draw(img_pil)

     # 텍스트 바운딩 박스 검출 (PaddleOCR 사용)
    result = recognizer.do_paddle_ocr(img_path)

    # 번역 작업을 위한 리스트
    translated_texts = []

    for line in result[0]:  # 여러 개의 텍스트 박스 처리
        box, text_info = line
        original_text = text_info[0]
        translated_text = translate_text(original_text, translator)  # 번역
        translated_texts.append((box, original_text, translated_text))
        print(f" - 원본: {original_text} -> 번역: {translated_text}")

    # 번역된 텍스트를 이미지에 삽입
    for box, original_text, translated_text in translated_texts:
        # 바운딩 박스 좌표 계산
        x_min, y_min = int(box[0][0]), int(box[0][1])
        x_max, y_max = int(box[2][0]), int(box[2][1])
        box_width = x_max - x_min

        # 폰트 설정 (PIL 사용)
        try:
            font_size = max(12, int(box_width * 0.1))  # 박스 크기에 따라 폰트 크기 조절
            font = ImageFont.truetype(FONT_PATH, font_size)

        except IOError:
            print("[경고] 한글 폰트를 찾을 수 없습니다. 기본 폰트 사용.")
            font = ImageFont.load_default()

        # 원본 텍스트 제거 (흰색 오버레이)
        draw.rectangle([x_min, y_min, x_max, y_max], fill="white")

        # 한글 텍스트 삽입
        draw.text((x_min, y_min), translated_text, font=font, fill="black")

    
    # 결과 저장
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    output_path = os.path.join(OUTPUT_FOLDER, os.path.basename(img_path))
    img_pil.save(output_path)
    print(f"✅ 결과 저장: {output_path}")

def process_image_with_mangaocr(img_path, recognizer, translator):
    print(f"[처리 중] {img_path} ...")
    img = cv2.imread(img_path)
    img_pil = Image.open(img_path)
    draw = ImageDraw.Draw(img_pil)

    translated_texts = []

    original_text = recognizer.do_manga_ocr(img_path)
    translated_text = translate_text(original_text, translator)
    print(f" - 원본: {original_text} -> 번역: {translated_text}")
    translated_texts.append((None, original_text, translated_text))


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="일본어 만화 자동 번역기")
    parser.add_argument("--ocr", choices=["paddleocr", "mangaocr"], default="paddleocr", help="사용할 OCR 엔진 선택")
    parser.add_argument("--translator", choices=["google", "openai", "m2m100"], default="google", help="번역기 선택")
    args = parser.parse_args()
    args.device = "cuda" if torch.cuda.is_available() else "cpu"

    recognizer = Recognizer(args)
    translator = Translator(args)

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    # 2. 이미지 처리
    images = [os.path.join(image_folder, f) for f in os.listdir(image_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    print('images', images)

    for img_path in images:
        if args.ocr == "paddleocr":
            process_image_with_paddleocr(img_path, recognizer, translator)
        elif args.ocr == "mangaocr":
            process_image_with_mangaocr(img_path, recognizer, translator)
        time.sleep(1)  # API 요청 제한 방지

    print("\n✅ 모든 이미지 번역 및 저장 완료!")