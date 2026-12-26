import os
from cv_module import DigitRecongnizer
from nlp_modul import WaybillaAnalyzer

def main():
    os.makedirs ("output", exist_ok=True)

    cv_bot = DigitRecongnizer()
    cv_bot.train()
    matrix_8x8 = cv_bot.preprocess_paint_image("input/img4.png")
    sector = cv_bot.predict_digit(matrix_8x8)

    nlp_bot = WaybillaAnalyzer()
    docs = nlp_bot.load_waybills_from_file("input/waybills.txt")
    tfidf_table = nlp_bot.analyze_all(docs)

    print ("Итоговый отчет")
    print(f"сектор доставки (по фото): [{sector}]")

    for parcel_name, row in tfidf_table.iterrows():
        print(f"{parcel_name} -> ключевое слово: '{row.idxmax()}' ({row.max()})")

if __name__ == "__main__":
    main()