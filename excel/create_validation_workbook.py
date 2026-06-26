# create_validation_workbook.py
# Programmatically generates a formatted Excel workbook with formulas to validate metrics and signals.

import os
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
import pandas as pd
import numpy as np

def create_excel_validation():
    print("Generating Excel Validation Workbook...")
    wb = openpyxl.Workbook()
    
    # ----------------------------------------------------
    # Styles
    # ----------------------------------------------------
    font_family = "Segoe UI"
    header_fill = PatternFill(start_color="1F497D", end_color="1F497D", fill_type="solid")
    header_font = Font(name=font_family, size=11, bold=True, color="FFFFFF")
    
    section_fill = PatternFill(start_color="DCE6F1", end_color="DCE6F1", fill_type="solid")
    section_font = Font(name=font_family, size=11, bold=True, color="1F497D")
    
    regular_font = Font(name=font_family, size=10)
    bold_font = Font(name=font_family, size=10, bold=True)
    
    border_thin = Border(
        left=Side(style='thin', color='D3D3D3'),
        right=Side(style='thin', color='D3D3D3'),
        top=Side(style='thin', color='D3D3D3'),
        bottom=Side(style='thin', color='D3D3D3')
    )
    border_total = Border(
        top=Side(style='thin', color='000000'),
        bottom=Side(style='double', color='000000')
    )
    
    align_center = Alignment(horizontal='center', vertical='center')
    align_left = Alignment(horizontal='left', vertical='center')
    align_right = Alignment(horizontal='right', vertical='center')

    # ----------------------------------------------------
    # Sheet 1: Signal Validation
    # ----------------------------------------------------
    ws1 = wb.active
    ws1.title = "Signal Validation"
    ws1.views.sheetView[0].showGridLines = True
    
    # Load first 50 rows of processed EUR/USD data
    features_path = "data/processed/features_full_cleaned_data.csv"
    if os.path.exists(features_path):
        df = pd.read_csv(features_path)
        eur = df[df["PairName"] == "EUR/USD"].sort_values("DateTime").head(50).copy()
    else:
        # Fallback dummy data
        np.random.seed(42)
        dates = pd.date_range("2026-01-01", periods=50, freq="h")
        close = 1.1000 + np.cumsum(np.random.normal(0, 0.001, 50))
        eur = pd.DataFrame({
            "DateTime": dates,
            "Close": close,
            "SMA_10": pd.Series(close).rolling(10).mean().fillna(1.1000),
            "SMA_50": pd.Series(close).rolling(50).mean().fillna(1.1000)
        })
        
    ws1.cell(row=1, column=1, value="Signal Indicators Validation (EUR/USD)").font = Font(name=font_family, size=14, bold=True, color="1F497D")
    ws1.row_dimensions[1].height = 25
    
    headers1 = ["Row ID", "DateTime", "Close Price", "Python SMA 10", "Excel SMA 10 (Formula)", "Validation Diff", "Python SMA 50", "Excel SMA 50 (Formula)", "Validation Diff"]
    for col_num, h in enumerate(headers1, 1):
        cell = ws1.cell(row=3, column=col_num, value=h)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = align_center
        cell.border = border_thin
    ws1.row_dimensions[3].height = 24
    
    # Populate price data
    for r_idx, row in eur.reset_index(drop=True).iterrows():
        excel_row = r_idx + 4
        ws1.row_dimensions[excel_row].height = 18
        
        ws1.cell(row=excel_row, column=1, value=r_idx + 1).font = regular_font
        ws1.cell(row=excel_row, column=2, value=str(row["DateTime"])[:19]).font = regular_font
        ws1.cell(row=excel_row, column=3, value=float(row["Close"])).font = regular_font
        ws1.cell(row=excel_row, column=4, value=float(row["SMA_10"])).font = regular_font
        
        # Excel SMA 10 formula
        if r_idx >= 9:
            formula_sma10 = f"=AVERAGE(C{excel_row-9}:C{excel_row})"
        else:
            formula_sma10 = f"=AVERAGE(C$4:C{excel_row})"
        ws1.cell(row=excel_row, column=5, value=formula_sma10).font = regular_font
        
        # Diff
        ws1.cell(row=excel_row, column=6, value=f"=D{excel_row}-E{excel_row}").font = regular_font
        
        ws1.cell(row=excel_row, column=7, value=float(row.get("SMA_50", row["Close"]))).font = regular_font
        
        # Excel SMA 50 formula
        if r_idx >= 49:
            formula_sma50 = f"=AVERAGE(C{excel_row-49}:C{excel_row})"
        else:
            formula_sma50 = f"=AVERAGE(C$4:C{excel_row})"
        ws1.cell(row=excel_row, column=8, value=formula_sma50).font = regular_font
        
        # Diff
        ws1.cell(row=excel_row, column=9, value=f"=G{excel_row}-H{excel_row}").font = regular_font
        
        # Format columns
        ws1.cell(row=excel_row, column=1).alignment = align_center
        ws1.cell(row=excel_row, column=2).alignment = align_left
        ws1.cell(row=excel_row, column=3).number_format = '0.00000'
        ws1.cell(row=excel_row, column=4).number_format = '0.00000'
        ws1.cell(row=excel_row, column=5).number_format = '0.00000'
        ws1.cell(row=excel_row, column=6).number_format = '0.0000E+00'
        ws1.cell(row=excel_row, column=7).number_format = '0.00000'
        ws1.cell(row=excel_row, column=8).number_format = '0.00000'
        ws1.cell(row=excel_row, column=9).number_format = '0.0000E+00'
        
        for c in range(1, 10):
            ws1.cell(row=excel_row, column=c).border = border_thin

    # ----------------------------------------------------
    # Sheet 2: Risk Validation
    # ----------------------------------------------------
    ws2 = wb.create_sheet(title="Risk Validation")
    ws2.views.sheetView[0].showGridLines = True
    
    ws2.cell(row=1, column=1, value="Value at Risk (VaR) & Portfolio Metrics Validation").font = Font(name=font_family, size=14, bold=True, color="1F497D")
    ws2.row_dimensions[1].height = 25
    
    # Left Side: Inputs & Calculations
    ws2.cell(row=3, column=1, value="Risk Parameters").font = section_font
    ws2.cell(row=3, column=1).fill = section_fill
    ws2.merge_cells("A3:B3")
    
    ws2.cell(row=4, column=1, value="Initial Capital").font = regular_font
    ws2.cell(row=4, column=2, value=100000).font = regular_font
    ws2.cell(row=4, column=2).number_format = '$#,##0'
    
    ws2.cell(row=5, column=1, value="Confidence Level").font = regular_font
    ws2.cell(row=5, column=2, value=0.95).font = regular_font
    ws2.cell(row=5, column=2).number_format = '0.0%'
    
    ws2.cell(row=6, column=1, value="Z-Score (95%)").font = regular_font
    ws2.cell(row=6, column=2, value="=NORM.S.INV(B5)").font = regular_font
    
    ws2.cell(row=8, column=1, value="Excel Calculated Metrics").font = section_font
    ws2.cell(row=8, column=1).fill = section_fill
    ws2.merge_cells("A8:B8")
    
    ws2.cell(row=9, column=1, value="Mean Daily Return").font = regular_font
    ws2.cell(row=9, column=2, value="=AVERAGE(E4:E103)").font = bold_font
    ws2.cell(row=9, column=2).number_format = '0.000%'
    
    ws2.cell(row=10, column=1, value="Daily Volatility").font = regular_font
    ws2.cell(row=10, column=2, value="=STDEV.S(E4:E103)").font = bold_font
    ws2.cell(row=10, column=2).number_format = '0.000%'
    
    ws2.cell(row=11, column=1, value="Annualized Sharpe (Rf=0)").font = regular_font
    ws2.cell(row=11, column=2, value="=DIVIDE(B9, B10, 0)*SQRT(252)").font = bold_font
    ws2.cell(row=11, column=2).number_format = '0.00'
    
    ws2.cell(row=13, column=1, value="Parametric VaR (95% Daily)").font = regular_font
    ws2.cell(row=13, column=2, value="=B4*(B9-B6*B10)").font = bold_font
    ws2.cell(row=13, column=2).number_format = '$#,##0.00'
    
    ws2.cell(row=14, column=1, value="Historical VaR (95% Daily)").font = regular_font
    ws2.cell(row=14, column=2, value="=B4*PERCENTILE.INC(E4:E103, 1-B5)").font = bold_font
    ws2.cell(row=14, column=2).number_format = '$#,##0.00'
    
    # Right Side: Returns sample
    headers2 = ["Day ID", "Mock Daily Returns"]
    for col_num, h in enumerate(headers2, 4):
        cell = ws2.cell(row=3, column=col_num, value=h)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = align_center
        
    np.random.seed(42)
    mock_returns = np.random.normal(0.0002, 0.006, 100)
    for i, r in enumerate(mock_returns):
        r_row = i + 4
        ws2.cell(row=r_row, column=4, value=i+1).font = regular_font
        ws2.cell(row=r_row, column=4).alignment = align_center
        
        cell_ret = ws2.cell(row=r_row, column=5, value=float(r))
        cell_ret.font = regular_font
        cell_ret.number_format = '0.0000%'
        
    # Borders
    for r in range(3, 15):
        ws2.cell(row=r, column=1).border = border_thin
        ws2.cell(row=r, column=2).border = border_thin
    for r in range(3, 104):
        ws2.cell(row=r, column=4).border = border_thin
        ws2.cell(row=r, column=5).border = border_thin

    # ----------------------------------------------------
    # Sheet 3: Position Sizing (Kelly)
    # ----------------------------------------------------
    ws3 = wb.create_sheet(title="Kelly Sizing Calculator")
    ws3.views.sheetView[0].showGridLines = True
    
    ws3.cell(row=1, column=1, value="Position Sizing & Kelly Criterion").font = Font(name=font_family, size=14, bold=True, color="1F497D")
    ws3.row_dimensions[1].height = 25
    
    headers3 = ["Strategy Attribute", "Value", "Notes"]
    for col_num, h in enumerate(headers3, 1):
        cell = ws3.cell(row=3, column=col_num, value=h)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = align_center
    
    # Add values
    strategy_details = [
        ("Portfolio Equity", 102450.00, "$#,##0.00", "Current total net asset value"),
        ("Win Rate (W)", 0.545, "0.0%", "Win percentage from historical trade log"),
        ("Avg Win Pips (A)", 24.5, "0.0", "Average pips gained on winning trades"),
        ("Avg Loss Pips (B)", 18.2, "0.0", "Average pips lost on losing trades"),
        ("Win/Loss Ratio (R)", "=B6/B7", "0.00", "Risk-Reward ratio of average win to average loss"),
        ("Full Kelly Fraction", "=B5-(1-B5)/B8", "0.00%", "Theoretical optimal allocation fraction"),
        ("Half Kelly Fraction (Safe)", "=B9*0.5", "0.00%", "Conservative half-Kelly allocation"),
        ("Max Lot Sizing Limit (15%)", "=B4*0.15/100000", "0.00", "Maximum standard lots capped at 15% capital"),
        ("Optimal Trade Lot Size", "=MIN(B10*B4/100000, B11)", "0.00", "Recommended lot sizing for next trade")
    ]
    
    for idx, (attr, val, num_fmt, note) in enumerate(strategy_details):
        r_num = idx + 4
        ws3.cell(row=r_num, column=1, value=attr).font = regular_font
        ws3.cell(row=r_num, column=3, value=note).font = regular_font
        
        val_cell = ws3.cell(row=r_num, column=2, value=val)
        val_cell.font = bold_font if "Optimal" in attr or "Fraction" in attr else regular_font
        if num_fmt:
            val_cell.number_format = num_fmt
            
        for c in range(1, 4):
            ws3.cell(row=r_num, column=c).border = border_thin
            
    # Autofit Column Widths across all sheets
    for sheet in wb.worksheets:
        for col in sheet.columns:
            max_len = 0
            for cell in col:
                val_str = str(cell.value or '')
                if val_str.startswith('='): # skip formulas for length
                    max_len = max(max_len, 10)
                else:
                    max_len = max(max_len, len(val_str))
            col_letter = get_column_letter(col[0].column)
            sheet.column_dimensions[col_letter].width = max(max_len + 3, 12)
            
    # Save file
    os.makedirs("excel", exist_ok=True)
    output_path = "excel/validation_workbook.xlsx"
    wb.save(output_path)
    print(f"Excel validation workbook successfully created at: {output_path}")

if __name__ == "__main__":
    create_excel_validation()
