"""Export editable figure artwork at an explicit final width in millimeters."""
from pathlib import Path
import io, re
import matplotlib.text as mtext
from pypdf import PdfReader, PdfWriter

def export_figure(fig, output, name, width_mm=175):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    fig.canvas.draw()
    original={t:t.get_fontsize() for t in fig.findobj(mtext.Text) if t.get_text()}
    scale=1.
    for _ in range(8):
        fig.canvas.draw()
        width=fig.get_tightbbox(fig.canvas.get_renderer()).width+.12
        scale=(width_mm/25.4)/width
        for t,size in original.items():
            panel=t.get_text() in list('abcdefghij') and t.get_fontweight() in ('bold',700)
            desired=8 if panel else min(6.8,max(5.5,size*scale))
            t.set_fontsize(desired/scale)
    fig.canvas.draw()
    width=fig.get_tightbbox(fig.canvas.get_renderer()).width+.12
    scale=(width_mm/25.4)/width
    kwargs=dict(bbox_inches='tight',pad_inches=.06,facecolor='white')
    # Raster charts are rendered at 400 dpi at final size. Embedded source
    # photographs still retain their original information/resolution.
    fig.savefig(output/(name+'.png'),dpi=400*scale,**kwargs)
    svg=io.StringIO();fig.savefig(svg,format='svg',dpi=400*scale,**kwargs)
    value=svg.getvalue()
    match=re.search(r'<svg[^>]*width="([\d.]+)pt" height="([\d.]+)pt"',value)
    if not match:raise RuntimeError('SVG physical size missing')
    w,h=map(float,match.groups());factor=(width_mm/25.4*72)/w
    value=value[:match.start()]+value[match.start():].replace(f'width="{match.group(1)}pt" height="{match.group(2)}pt"',f'width="{w*factor:.6f}pt" height="{h*factor:.6f}pt"',1)
    (output/(name+'.svg')).write_text(value)
    buf=io.BytesIO();fig.savefig(buf,format='pdf',dpi=400*scale,**kwargs);buf.seek(0)
    page=PdfReader(buf).pages[0];page.scale_by((width_mm/25.4*72)/float(page.mediabox.width))
    writer=PdfWriter();writer.add_page(page)
    with (output/(name+'.pdf')).open('wb') as f:writer.write(f)
