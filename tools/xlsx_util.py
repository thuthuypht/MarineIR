"""Small openpyxl helpers for the expert workbooks: Arial everywhere, wrapped tables, guide sheets with row heights."""
import math

FONT = "Arial"
HEAD_FILL = "D9E2F3"     # header of read-only columns
FILL_IN = "FFF2CC"       # columns the expert fills in
TITLE_SIZE = 14


def _openpyxl():
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    return Alignment, Border, Font, PatternFill, Side


def lines_needed(text, width_chars):
    if text is None:
        return 1
    n = 0
    for seg in str(text).split("\n"):
        n += max(1, math.ceil(len(seg) * 0.92 / max(width_chars, 1)))
    return n


def fit_height(ws, row, widths_by_col, values, base=15.0, cap=400):
    """Set a row height that shows every wrapped cell (Excel does not auto-fit rows written by openpyxl)."""
    need = 1
    for col, val in values.items():
        need = max(need, lines_needed(val, widths_by_col.get(col, 10)))
    ws.row_dimensions[row].height = min(cap, base * need + 3)


def table(ws, header, rows, start_row=1, widths=None, fill_cols=(), freeze=True, autofilter=True, heights=True):
    """Header + rows with Arial, wrap and top alignment. fill_cols: header names highlighted as to-fill."""
    Alignment, Border, Font, PatternFill, Side = _openpyxl()
    from openpyxl.utils import get_column_letter
    widths = widths or {}
    thin = Side(style="thin", color="BFBFBF")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    for j, h in enumerate(header, 1):
        c = ws.cell(row=start_row, column=j, value=h)
        c.font = Font(name=FONT, bold=True)
        c.fill = PatternFill("solid", fgColor=FILL_IN if h in fill_cols else HEAD_FILL)
        c.alignment = Alignment(wrap_text=True, vertical="center")
        c.border = border
        ws.column_dimensions[get_column_letter(j)].width = widths.get(h, 14)
    wrap = Alignment(wrap_text=True, vertical="top")
    body = Font(name=FONT)
    for i, r in enumerate(rows, start_row + 1):
        for j, v in enumerate(r, 1):
            c = ws.cell(row=i, column=j, value=v)
            if c.font is None or c.font.name != FONT or not getattr(c, "hyperlink", None):
                c.font = body
            c.alignment = wrap
            c.border = border
        if heights:
            fit_height(ws, i, {j: widths.get(h, 14) for j, h in enumerate(header, 1)}, {j: v for j, v in enumerate(r, 1)})
    last = get_column_letter(len(header))
    if freeze:
        ws.freeze_panes = ws.cell(row=start_row + 1, column=1)
    if autofilter and rows:
        ws.auto_filter.ref = f"A{start_row}:{last}{start_row + len(rows)}"
    return start_row + len(rows)


def link(cell, url, text=None):
    _, _, Font, _, _ = _openpyxl()
    if text is not None:
        cell.value = text
    if url:
        cell.hyperlink = url
        cell.font = Font(name=FONT, color="0563C1", underline="single")


class Guide:
    """A guide sheet: titles, paragraphs and bullets merged across the sheet width; small tables in place."""

    def __init__(self, ws, widths=(30, 55, 55)):
        from openpyxl.utils import get_column_letter
        self.ws, self.row = ws, 1
        self.widths = list(widths)
        self.ncol = len(widths)
        self.total = sum(widths)
        for j, w in enumerate(widths, 1):
            ws.column_dimensions[get_column_letter(j)].width = w
        ws.sheet_view.showGridLines = False

    def _merged(self, text, font, fill=None, height_base=15.0):
        Alignment, _, Font, PatternFill, _ = _openpyxl()
        ws, r = self.ws, self.row
        c = ws.cell(row=r, column=1, value=text)
        c.font = font
        c.alignment = Alignment(wrap_text=True, vertical="top")
        if fill:
            c.fill = PatternFill("solid", fgColor=fill)
        if self.ncol > 1:
            ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=self.ncol)
        ws.row_dimensions[r].height = min(409, height_base * lines_needed(text, self.total) + 4)
        self.row += 1
        return c

    def title(self, text):
        _, _, Font, _, _ = _openpyxl()
        self._merged(text, Font(name=FONT, bold=True, size=TITLE_SIZE), height_base=20)

    def h(self, text):
        _, _, Font, _, _ = _openpyxl()
        self.gap()
        self._merged(text, Font(name=FONT, bold=True, size=12, color="1F3864"), height_base=17)

    def p(self, text, bold=False, fill=None):
        _, _, Font, _, _ = _openpyxl()
        return self._merged(text, Font(name=FONT, bold=bold), fill=fill)

    def bullets(self, items):
        for it in items:
            self.p("• " + it)

    def numbered(self, items):
        for i, it in enumerate(items, 1):
            self.p(f"{i}. {it}")

    def gap(self):
        self.row += 1

    def table(self, header, rows, fill_cols=()):
        """Trailing empty header names ("") are merged into the last named column."""
        from openpyxl.utils import get_column_letter
        widths = {h: self.widths[j] for j, h in enumerate(header) if h}
        real = len(header)
        while real > 1 and not header[real - 1]:
            real -= 1
        start = self.row
        end = table(self.ws, header, rows, start_row=start, widths=widths, fill_cols=fill_cols,
                    freeze=False, autofilter=False, heights=False)
        for j, w in enumerate(self.widths, 1):   # restore the sheet's column widths
            self.ws.column_dimensions[get_column_letter(j)].width = w
        col_w = {j: self.widths[j - 1] for j in range(1, real)}
        col_w[real] = sum(self.widths[real - 1:len(header)])
        for r in range(start, end + 1):
            if real < len(header):
                self.ws.merge_cells(start_row=r, start_column=real, end_row=r, end_column=len(header))
            if r > start:
                vals = {j: self.ws.cell(row=r, column=j).value for j in range(1, real + 1)}
                fit_height(self.ws, r, col_w, vals)
        self.row = end + 1
        return end

    def kv(self, key, value, value_is_formula=False, number_format=None):
        Alignment, _, Font, _, _ = _openpyxl()
        a = self.ws.cell(row=self.row, column=1, value=key)
        a.font = Font(name=FONT, bold=True)
        b = self.ws.cell(row=self.row, column=2, value=value)
        b.font = Font(name=FONT)
        b.alignment = Alignment(horizontal="left")
        if number_format:
            b.number_format = number_format
        self.row += 1
        return b


def print_fit(ws):
    """Landscape A4, all columns on one page width (rows flow onto as many pages as needed)."""
    ws.page_setup.orientation = "landscape"
    ws.page_setup.paperSize = ws.PAPERSIZE_A4
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.print_options.gridLines = False
    ws.page_margins.left = ws.page_margins.right = 0.4


def arial_everywhere(wb):
    """Give every written cell without an explicit font the Arial font (keeps bold/colour where set); print setup."""
    _, _, Font, _, _ = _openpyxl()
    for ws in wb.worksheets:
        print_fit(ws)
        for row in ws.iter_rows():
            for c in row:
                if c.value is not None and (c.font is None or c.font.name != FONT):
                    f = c.font
                    c.font = Font(name=FONT, bold=f.bold, italic=f.italic, color=f.color, size=f.size,
                                  underline=f.underline)
