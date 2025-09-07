import openpyxl


class ExcelExporter:
    def export_stats(self, results: list, save_path: str):
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Evaluation Results"

        ws.append(["Metryka / Wynik"])
        for line in results:
            ws.append([line])

        wb.save(save_path)
