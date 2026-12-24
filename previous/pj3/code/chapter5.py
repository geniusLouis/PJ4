"""Update only the test evaluation chapter. Every number comes from saved predictions or logs."""
import argparse
import json
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

from evaluate import ROOT, SETS, METHODS, manifest, read, check, metrics, digest, selected

LABEL = {"food101":"Food-101", "imagenette":"Imagenette", "scratch":"端到端", "transfer":"迁移学习"}
# The worked examples below refer to these two specific prediction files.
SUPP_SHA = {"food101": "dbc88b3559e312bd69384da02cf137abf414f0c485a2d9c67fd68c090ad308ae",
            "imagenette": "2c9055bb67be2d513ccf2714fa90a567e39f1ce5b6d1c52a6c87b881ed9fce3e"}
SOURCE = ROOT/"report"/"Project3-2-2.docx"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


class Chapter:
    def __init__(self, path):
        self.doc = d = Document(path)
        start, end = [next(p for p in d.paragraphs if p.style.name == "Heading 1" and
                           p.text.startswith(f"第 {i} 章")) for i in (5, 6)]
        byline = start._p.getnext()
        check("杨晓芳" in "".join(byline.itertext()), "Unexpected Chapter 5 author")
        self.anchor = end._p
        while byline.getnext() is not self.anchor:
            byline.getparent().remove(byline.getnext())

    def para(self, text="", kind="body", page=False):
        p = self.doc.add_paragraph(style="Heading 2" if kind=="h" else "Normal")
        self.anchor.addprevious(p._p)
        fmt = p.paragraph_format
        if page:
            fmt.page_break_before = True
        if kind == "body":
            if "报告正文" in self.doc.styles:
                p.style = "报告正文"
            else:
                # Older source reports do not contain the shared paragraph style.
                fmt.line_spacing = 1.5
                fmt.space_before = fmt.space_after = Pt(0)
                fmt.first_line_indent = Pt(22)
                p._p.pPr.ind.set(qn("w:firstLineChars"), "200")
        else:
            fmt.space_after = Pt(4)
            fmt.line_spacing = Pt(19 if kind=="h" else 13)
        if kind in ("cap","h","img"):
            fmt.keep_with_next = True
        if kind in ("code","cap","eq","img"):
            fmt.keep_together = True
        if kind in ("cap","img","eq","legend"):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(text)
        if kind=="code":
            r.font.name="Consolas"
            r.font.size=Pt(9)
        elif kind in ("cap","eq","legend"):
            r.font.size=Pt(10)
            r.bold=kind=="cap"
        if kind=="body":
            r.font.name="Times New Roman"
            r._r.rPr.rFonts.set(qn("w:eastAsia"),"宋体")
        return p

    def h(self, text, page=False):
        return self.para(text, "h", page)

    def table(self, title, header, rows, widths):
        self.para(title,"cap")
        t = self.doc.add_table(rows=1+len(rows), cols=len(widths))
        self.anchor.addprevious(t._tbl)
        t.style = "Table Grid"
        t.autofit = False
        for col,w in zip(t.columns,widths):
            col.width=Cm(w)
        for i,values in enumerate([header]+rows):
            tr=t.rows[i]._tr.get_or_add_trPr()
            tr.append(OxmlElement("w:cantSplit"))
            if i==0:
                tr.append(OxmlElement("w:tblHeader"))
            for j,(v,w) in enumerate(zip(values,widths)):
                c=t.cell(i,j)
                c.width=Cm(w)
                p=c.paragraphs[0]
                p.paragraph_format.space_after=Pt(1)
                p.paragraph_format.space_before=Pt(1)
                p.paragraph_format.line_spacing=Pt(13)
                if j and (str(v)[0].isdigit() or i==0):
                    p.alignment=WD_ALIGN_PARAGRAPH.CENTER
                r=p.add_run(str(v))
                r.bold=i==0
                r.font.name="Times New Roman"
                r._r.rPr.rFonts.set(qn("w:eastAsia"),"宋体")
                r.font.size=Pt(9.5)
                if i==0:
                    fill=OxmlElement("w:shd")
                    fill.set(qn("w:fill"),"E7EEF4")
                    c._tc.get_or_add_tcPr().append(fill)

    def matrix(self, path, title):
        p=self.para(kind="img")
        p.paragraph_format.line_spacing=1.0
        p.add_run().add_picture(str(path),width=Cm(13.3))
        self.para(title, "legend")


def results(path, ds):
    names,test=manifest(ds)
    predictions=read(path/"predictions.csv")
    scores,rows,m=metrics(names,test,predictions)
    check(scores==load(path/"metrics.json"),"Stale metric file")
    return scores,rows,m


def build(args):
    c=Chapter(args.source)
    p,h,table=c.para,c.h,c.table
    supp=args.supplement
    fresh=args.base.resolve()!=ROOT.resolve()
    ev=args.base/"results"/"evaluation"
    ref=ROOT/"results"/"evaluation"
    verify=load(ref/"audit.json") if (ref/"audit.json").is_file() else None
    experiments=[]
    for ds in SETS:
        names,test=manifest(ds)
        for method in METHODS:
            s,ck=selected(args.base,ds,method,names)
            experiments.append((ds,method,s,ck))
    models=[]
    if not supp:
        for ds,method,s,ck in experiments:
            path=ev/ds/method
            run=load(path/"run.json")
            check(ck.is_file() and run["checkpoint_sha256"]==s["checkpoint_sha256"] and
                  run["predictions_sha256"]==digest((path/"predictions.csv").read_bytes()),"Run mismatch")
            scores,rows,m=results(path,ds)
            models.append((ds,method,s,path,scores,rows,m))
    h("5.1  评估对象与测试集")
    if supp:
        p("本章统一测试清单、推理方法和评分规则。通过逐图预测，可以从总体分数追溯到具体类别和错例。")
        p("原始最优权重尚未交接。第 5.3 至 5.5 节用独立训练的轻量 CNN 演示评估流程，四组 ResNet-18 测试成绩仍待实测。")
    else:
        p("本章在 Food-101 和 Imagenette 测试集上比较端到端训练与迁移学习两种方案。每个数据集上的两种 ResNet-18 模型使用相同的测试图片、预处理方法和评价指标。")
    p("测试图片按 PJ3 数据清单中的 test 标记选取。Imagenette 压缩包中的 val 目录对应本项目的测试集。")
    table("表 5-1  测试集规模与类别分布",["数据集","类别数","测试图像数","每类图像数","混淆矩阵规模"],
          [["Food-101",6,"1,500","250","6 × 6"],["Imagenette",10,"3,925","357–419","10 × 10"]],
          [3.1,2.0,3.1,3.1,3.7])
    if verify:
        check([verify[d]["decoded"] for d in SETS]==[1500,3925],"Incomplete audit")
        p("两份清单共包含 5,425 张测试图像，均能正常解码。样本编号无重复，文件路径、顺序和真实标签均与 PJ2 一致。"+
          ("" if supp else "每张图像由两种模型各预测一次，四组实验共得到 10,850 条预测记录。"))
    h("5.2  前向推理与评价指标")
    p("测试时先按 EXIF 方向解码为 RGB，按比例将短边缩放至 256 像素，再中心裁剪为 224 × 224。像素除以 255 后逐通道减均值（0.485、0.456、0.406），再除以标准差（0.229、0.224、0.225）。测试关闭随机翻转与随机裁剪，确保重复读取时输入一致。")
    intro=p("模型接收形状为 B × 3 × 224 × 224 的输入。残差骨干经过全局平均池化，为每张图输出 512 维向量 h。线性层计算 z = Wh + b，得到 6 个或 10 个类别分数。下列代码摘自统一评估逻辑，省略校验和文件写出。")
    snippet=p('ckpt = torch.load(path, map_location="cpu", weights_only=True)\n'
      'model = build_model(len(names), pretrained=False,\n'
      '                    freeze_backbone=(method == "transfer"))\n'
      'model.load_state_dict(ckpt["model_state_dict"], strict=True)\n'
      'model.to(device).eval()\n'
      'with torch.inference_mode():\n'
      '    for images, targets, ids in loaders["test"]:\n'
      '        logits = model(images.to(device))\n'
      '        top = logits.argmax(dim=1).cpu().tolist()', "code")
    explanation=p("先用 torch.load 将权重读入内存。检查点含骨干和分类层，无须重新下载预训练参数。严格加载会检查参数及缓冲区的键。eval() 让批归一化层使用保存的统计量，inference_mode() 关闭梯度记录。")
    intro.paragraph_format.page_break_before=True
    intro.paragraph_format.keep_with_next=True
    snippet.paragraph_format.keep_with_next=True
    explanation.paragraph_format.keep_together=True
    p("argmax(dim=1) 在每一行选取得分最高的类别。Softmax 对每个分数取指数后再除以相同的正数，不改变大小顺序，因此只求第一名时可省略。最后一批即使不足 32 张也全部计入，依次保留样本编号、真实类别与预测类别。")
    p("汇总每张测试图像的真实类别和预测类别，得到混淆矩阵 M，并据此计算各项评价指标。第 i 行第 j 列记录真实类别为 i、预测类别为 j 的图像数量。对类别 k，记对角元为 T，第 k 行之和为 R，第 k 列之和为 P，则漏判数为 R − T，误报数为 P − T。")
    p("精确率 = T / P　　　　召回率 = T / R　　　　F1 = 2T / (R + P)","eq")
    p("准确率 = 对角线之和 / 总样本数　　　Macro-F1 = 各类别 F1 之和 / 类别数","eq")
    p("精确率回答“预测成这一类的图片有多少是真的”，召回率回答“实际属于这一类的图片找回了多少”。若没有图片被预测为某类，该类精确率按 0 处理。Macro-F1 先计算每一类的 F1 再平均，每一类权重相同。")
    p("程序用 scikit-learn 计算指标，再由矩阵独立复算。原始计数相加应等于测试集大小。将每行除以该类真实数量后，对角线就是召回率，便于比较样本数不同的类别。")
    if supp:
        h("5.3  评分程序核验与补充实验",True)
        checks=read(ref/"pj2_check.csv")
        check(len(checks)==4 and all(x["matches_pj2"]=="True" for x in checks),"Missing checks")
        p("用 PJ2 保存的逐图预测检验评分程序。先按 sample_id 比对顺序和真实类别，再用第 5.2 节的同一套函数重算指标。四组结果均与 PJ2 汇总值一致，误差小于 10⁻¹²。另将末行删除、调换顺序、重复编号或写入无效预测类别，程序均能检出。")
        table("表 5-2  PJ2 逐图预测复算结果",["数据集","特征","正确数 / 总数","准确率","Macro-F1"],
              [[LABEL[r["dataset"]],"HSV" if r["method"]=="global" else "SIFT 词袋",
                f'{int(r["correct"]):,} / {int(r["n"]):,}',f'{float(r["accuracy"]):.2%}',f'{float(r["macro_f1"]):.4f}'] for r in checks],
              [3.1,2.8,3.5,2.7,2.9])
        h("补充实验的训练与选模")
        p("为独立检验从原图到测试表格的完整过程，在 CPU 上用 NumPy 实现四层卷积网络，按同一份清单分别训练。每张图按比例缩放并居中取 72 × 72 区域，训练时随机裁出 64 × 64 并随机水平翻转，验证和测试固定使用中心区域。")
        p("第一层将 4 × 4 像素块展开成 48 维向量，每个位置共用同一权重矩阵，等价于核大小和步长均为 4 的卷积。后续三层均使用步长为 2 的 2 × 2 卷积，四层输出通道依次为 24、48、80、128。每层沿通道做层归一化，再用 ReLU 将负值置零。最后对 2 × 2 空间位置求均值，得到 128 维特征并送入线性分类层。")
        p("随机种子 42，批量 64，训练 10 轮。交叉熵取真实类别预测概率的负对数，反向传播用链式法则逐层计算梯度。AdamW 跟踪梯度的一阶和二阶矩，另施加 0.01 的权重衰减。学习率从 0.00305 开始按余弦曲线下降。每次验证 Macro-F1 严格提高时保存权重，训练结束后重新加载最佳权重再测试。")
        records=[]
        for ds in SETS:
            path=ROOT/"results"/"supplement"/ds
            hist=load(path/"history.json")
            s,rows,m=results(path,ds)
            check(digest((path/"predictions.csv").read_bytes().replace(b"\r\n",b"\n")) == SUPP_SHA[ds], "Supplement changed. Recheck numerical examples before regenerating.")
            records.append([LABEL[ds],f'{s["correct"]:,} / {s["n"]:,}',f'{s["accuracy"]:.2%}',f'{s["macro_f1"]:.4f}'])
            models.append((ds,"cnn",hist,path,s,rows,m))
        table("表 5-3  轻量 CNN 的测试结果",["数据集","正确数 / 总数","准确率","Macro-F1"],records,[3.5,4.5,3.5,3.5])
        p("表中 F1 均为宏平均。轻量 CNN 在 Food-101 比 SIFT 词袋少判对 7 张，在 Imagenette 多判对 550 张。两套数据上的排序不同，说明仅凭模型种类不能推断结果。补充网络的输入分辨率、层数及特征维度均与 ResNet-18 不同。")
    else:
        h("5.3  四组 ResNet-18 的测试表现",True)
        env=load(models[0][3]/"run.json")
        p(f'评估使用 Python {env["python"]}、PyTorch {env["torch"]}、torchvision {env["torchvision"]}，设备为 {env["device"]}，采用 FP32。批量为 {env["batch_size"]}，数据加载工作进程数为 {env["workers"]}。所有检查点均已核对摘要和类别顺序，预测逐行覆盖官方测试清单。')
        table("表 5-2  四组 ResNet-18 模型的测试结果",["数据集","训练方式","正确数 / 总数","准确率","Macro-F1"],
              [[LABEL[ds],LABEL[method],f'{s["correct"]:,} / {s["n"]:,}',f'{s["accuracy"]:.2%}',f'{s["macro_f1"]:.4f}'] for ds,method,_,_,s,_,_ in models],
              [3.1,2.9,3.4,2.7,2.9])
        for ds in SETS:
            a,b=[r[4] for r in models if r[0]==ds]
            p(f'{LABEL[ds]} 上，以端到端为参照，迁移模型的正确数变化为 {b["correct"]-a["correct"]:+d} 张，准确率变化 {(b["accuracy"]-a["accuracy"])*100:+.2f} 个百分点，Macro-F1 变化 {b["macro_f1"]-a["macro_f1"]:+.4f}。')
        p("同一数据集内，两种训练方案使用相同的测试图片。模型的初始化方式和允许更新的参数范围同时发生变化，因此这里的差值衡量整个训练方案的差异，不能将其完全归因于预训练或冻结操作中的某一项。那么就产生了一个问题，同一张图片，两种模型是否都能认对？")
        paired=[]
        for ds in SETS:
            a,b=[read(r[3]/"predictions.csv") for r in models if r[0]==ds]
            counts=[0]*4
            for x,y in zip(a,b):
                check((x["sample_id"],x["y_true"])==(y["sample_id"],y["y_true"]),"Pairing error")
                counts[2*int(x["y_pred"]!=x["y_true"])+int(y["y_pred"]!=y["y_true"])]+=1
            paired.append([LABEL[ds],*counts])
        table("表 5-3  逐图配对统计（张）",["数据集","都正确","仅端到端正确","仅迁移正确","都错误"],
              paired,[3.1,2.35,3.6,3.5,2.45])
        p("只看总正确数会掩盖两类方向相反的变化。把只由迁移模型判对的图片数减去只由端到端模型判对的图片数，恰好等于两者正确数之差。两者都判错时，预测的错误类别也可能不同。")
        ex=models[0][5][0]
        p(f'以端到端模型的寿司类为例，真实寿司有 {ex["support"]} 张，预测为寿司的有 {ex["predicted"]} 张，其中 {ex["tp"]} 张命中。精确率为 {ex["tp"]} / {ex["predicted"]} = {ex["precision"]:.2%}，召回率为 {ex["tp"]} / {ex["support"]} = {ex["recall"]:.2%}。该类 F1 为 {2*ex["tp"]} / {ex["predicted"]+ex["support"]} = {ex["f1"]:.4f}。')
    for i,(ds,method,meta,path,s,rows,m) in enumerate(models):
        name=LABEL[ds]+(" 轻量 CNN（补充实验）" if supp else " ResNet-18 "+LABEL[method])
        h(f"5.{4+i}  {name}",True)
        table(f"表 5-{i+4}  逐类测试结果",["类别","真实数","预测数","正确数","精确率","召回率","F1"],
            [[r["label"],r["support"],r["predicted"],r["tp"],f'{r["precision"]:.2%}',f'{r["recall"]:.2%}',f'{r["f1"]:.4f}'] for r in rows],
            [3.65,1.7,1.7,1.7,2.05,2.05,2.15])
        c.matrix(path/"confusion.png", f"图 5-{i+1}  {name}。行是真实类别，列是预测类别，百分比按行计算。")
        if supp and ds=="food101":
            p("以寿司为例，250 张真实寿司中判对 122 张，漏判 128 张。模型一共预测了 330 张寿司，其中 208 张为误报。因此精确率为 122 / 330 = 36.97%，召回率为 122 / 250 = 48.80%，F1 为 244 / 580 = 0.4207。")
            p("最大单向错分为寿司被判成墨西哥卷饼，共 52 张，占真实寿司的 20.8%。反方向只有 41 张。两格分开读取才能看清错误方向。六类样本量相同，准确率等于平均召回率，但仍可与 Macro-F1 不同。")
        elif supp:
            p("降落伞的 F1 最高（0.7332）。链锯仅识别出 114 / 386 张，召回率为 29.53%，明显低于总体准确率 59.08%。其中 57 张被判作圆号。最大单向错分是教堂被判作圆号，共 64 张，反方向为 50 张。矩阵能定位错例，具体原因还需查看原图。")
        else:
            low,high=sorted(rows,key=lambda r:r["f1"])[::len(rows)-1]
            p(f'按逐类 F1 排序，{high["label"]} 为 {high["f1"]:.4f}，{low["label"]} 为 {low["f1"]:.4f}。后者在 {low["support"]} 张真实样本中判对 {low["tp"]} 张，漏判 {low["support"]-low["tp"]} 张，同时有 {low["predicted"]-low["tp"]} 张其他类别被误报为该类。')
            if s["most_confused"]:
                a,b,n=s["most_confused"]
                idx={r["label"]:r["label_id"] for r in rows}
                p(f'最大单向错分为 {a} 被识别成 {b}，共 {n} 张，占 {a} 真实样本的 {n/m[idx[a]].sum():.2%}。相反方向共有 {m[idx[b],idx[a]]} 张。')
    h(f"5.{4+len(models)}  误差来源与结果交接",True)
    p("Food-101 的训练图 waffles/961486 与测试图 waffles/899285 经方向校正后像素完全一致。为了保持与 PJ2 一致，主指标保留此样本。单张图片最多改变 1 / 1,500，即约 0.067 个百分点的固定分母准确率。"+
      ("补充模型把该测试图判成了提拉米苏，剔除后为 648 / 1,499 = 43.23%。这个敏感性检查不替代主结果。" if supp else "重复图片带来的潜在影响应与原划分一起说明。"))
    if not supp:
        for ds,method,_,folder,scores,_,_ in models:
            if ds!="food101":
                continue
            repeat=next(r for r in read(folder/"predictions.csv") if r["sample_id"]=="waffles/899285")
            adjusted=scores["correct"]-int(repeat["y_pred"]==repeat["y_true"])
            p(f'{LABEL[method]}模型将该图判为 {repeat["y_pred"]}。剔除该图后，准确率为 {adjusted:,} / 1,499 = {adjusted/1499:.2%}，主表仍按 1,500 张计分。')
    p("Imagenette 的类别来自 ImageNet，迁移模型在预训练时已接触相关类别。类别相同不能证明测试图片在预训练时出现过。当前没有完成样本级重合排查，因此不将迁移指标解释为对全新类别的识别能力。")
    p("固定中心裁剪可统一输入，也可能裁掉靠近边缘的主体。某一错分格偏大时，应先按真实类别和预测类别筛选逐图记录，再通过 sample_id 回到原图检查。仅凭矩阵无法证明背景、光照或裁剪导致某次错误。")
    h("评估步骤与输出文件")
    if supp:
        p("在仓库根目录执行以下 PowerShell 命令。$pj2 指向 PJ2 工程中的 code 目录。前两行定义路径，随后依次核对原始图片、训练补充网络、复算 PJ2 指标和输出补充结果。")
        p(r'$pj2 = "..\..\PJ2\PJ2-Image-Classification\code"'+'\n'+
          r'$raw = "$pj2\data\raw"'+'\n'+
          'python code/evaluate.py --audit-only --raw-root $raw\n'
          'python code/supplement_cnn.py --raw-root $raw\n'
          'python code/check_evaluation.py --supplement runs/supplement '+chr(96)+'\n'
          r'    --pj2-results "$pj2\results"', "code")
        p("原组权重放入 runs 目录后，使用下列命令测试四个模型。评估前先检查四份权重的 SHA-256，缺少文件或记录不匹配时停止。")
    else:
        p("在项目根目录运行以下 PowerShell 命令。先用已有权重文件进行测试，再根据测试结果生成报告。")
    base_flag=""
    if fresh:
        p("$raw 指向原图根目录，$base 指向存放权重文件和训练摘要的实验目录。")
        p(r'$raw = "..\..\PJ2\PJ2-Image-Classification\code\data\raw"'+'\n'+
          f'$base = "runs/{args.base.name}"',"code")
        base_flag=" --base $base"
    p("python code/evaluate.py --raw-root $raw"+base_flag+"\npython code/chapter5.py"+base_flag,"code")
    p("总体结果见 summary.csv，逐类指标见 per_class.csv。混淆矩阵分别保留原始计数和行比例。逐图文件 predictions.csv 包含 sample_id、y_true、y_pred 三列，类别字段与 PJ2 一样使用名称。第 6 章按编号一对一连接，先核对真实标签，再统计仅一种方法判对、共同判对或共同判错的数量。")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    check(args.out.resolve()!=args.source.resolve(), "Write a separate document")
    c.doc.save(args.out)
    print(args.out)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source",type=Path,default=SOURCE)
    ap.add_argument("--base",type=Path,default=ROOT)
    ap.add_argument("--supplement",action="store_true",help="Document only the independent CPU experiment")
    ap.add_argument("--out",type=Path)
    args=ap.parse_args()
    if args.out is None:
        args.out=args.base/"report"/("Project3-2-2-supplement.docx" if args.supplement else "Project3-2-2-evaluated.docx")
    build(args)
