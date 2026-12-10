"""Stack existing scientific metric and weight panels without recomputing results."""
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw,ImageFont


def main():
    root=Path('results/independent_routers_v1/reds4_six_way56/per_video_views')
    out=root/'combined';out.mkdir(exist_ok=True)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',34)
    for scene in ['000','011','015','020']:
        bars=Image.open(root/'bars'/f'{scene}_clean.png').convert('RGB')
        weights=Image.open(root/'weights'/f'{scene}_clean.png').convert('RGB')
        width=max(bars.width,weights.width)
        # Retain all original pixels; enlarge only the narrower panel proportionately.
        def fit(image):
            return image if image.width==width else image.resize((width,round(image.height*width/image.width)),Image.Resampling.LANCZOS)
        bars,weights=fit(bars),fit(weights)
        header=86;gap=74
        canvas=Image.new('RGB',(width,header+bars.height+gap+weights.height+20),'white')
        draw=ImageDraw.Draw(canvas)
        draw.text((28,20),f'REDS4 {scene}｜标准输入｜指标与权重一页对照',font=font,fill='black')
        canvas.paste(bars,(0,header))
        y=header+bars.height
        draw.rectangle((0,y,width,y+gap),fill='#edf1f6')
        draw.text((28,y+16),'下方：答案权重与网络预测权重（对应片段范围见图内标注）',font=font,fill='black')
        canvas.paste(weights,(0,y+gap))
        canvas.save(out/f'{scene}_clean_combined.png')
        print(scene,canvas.size)


if __name__=='__main__':main()
