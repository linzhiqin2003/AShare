"""用整数键判别并列、相邻值差及零方差，窗口统计和读出使用 float32。"""

from .kernels import source
from .order_keys import _ratio

# 当两个值的阶码相邻时，先在整数域做差，再进入 float32 窗口。
# 其余情况没有严重相消，直接用 float32 差值。
_DISTANCE = """
    {
        U64 a=KEYS[i-k*n], b=KEYS[i];
        int ea=(int)((a>>52)&2047), eb=(int)((b>>52)&2047);
        U64 ma=ea ? (a&(one-1))|one : 0, mb=eb ? (b&(one-1))|one : 0;
        I64 u=(a>>63) ? -(I64)ma : (I64)ma;
        I64 z=(b>>63) ? -(I64)mb : (I64)mb;
        float sa=ea>=897 && ea<1151 ? AS_FLOAT((unsigned int)(ea-896)<<23) : 0.0f;
        float sb=eb>=897 && eb<1151 ? AS_FLOAT((unsigned int)(eb-896)<<23) : 0.0f;
        float base=(float)z*0x1.0p-52f*sb;
        if(k==0) ORIGIN=base;
        float d;
        if(ea==eb) d=(float)(u-z)*0x1.0p-52f*sa;
        else if(ea==eb+1) d=(float)(u*2-z)*0x1.0p-52f*sb;
        else if(eb==ea+1) d=(float)(u-z*2)*0x1.0p-52f*sa;
        else d=(float)u*0x1.0p-52f*sa-base;
        if (IS_LOG) {
            // 窗口内 log(a)-log(b) 在价格或金额相近时改算 log1p((a-b)/b)。
            float r=d/base;
            float value=(float)u*0x1.0p-52f*sa;
            // t=r/(2+r)，当 |r|<1/8 时 |t|<1/15，取 2*atanh(t) 到七次项。
            if (r>-0.125f && r<0.125f) {
                float t=r/(2.0f+r), t2=t*t;
                d=2.0f*t*(1.0f+t2*(1.0f/3.0f+t2*(1.0f/5.0f+t2/7.0f)));
            } else d=LOGF(value/base);
            if(k==0) {
                float rel=eb==1023 ? (float)(z-(I64)one)*0x1.0p-52f :
                    (eb==1022 ? (float)(z-(I64)(one<<1))*0x1.0p-53f : base-1.0f);
                if(rel>-0.125f && rel<0.125f) {
                    float t=rel/(2.0f+rel), t2=t*t;
                    ORIGIN=2.0f*t*(1.0f+t2*(1.0f/3.0f+t2*(1.0f/5.0f+t2/7.0f)));
                } else ORIGIN=LOGF(base);
            }
        }
        DISTANCE[k]=d;
        ACCUM+=d;
    }
"""


def _distance(axis):
    return (
        _DISTANCE.replace("KEYS", "key_" + axis)
        .replace("IS_LOG", "LOG_" + axis.upper())
        .replace("ORIGIN", axis + "0")
        .replace("DISTANCE", "d" + axis)
        .replace("ACCUM", "s" + axis)
    )


_WINDOW = """
    int i=COL_INDEX;
    int n=shape_in[1], w=shape_in[2];
    if (i>=shape_in[0]) return;
    if (i<(w-1)*n) {out[i]=NAN_F;return;}
    U64 one=(U64)1<<52;
    if (RANK) {
        U64 a=key_x[i], sign=(U64)1<<63, mag_mask=sign-1;
        U64 pivot=(a&mag_mask)==0 ? sign : (a&sign ? ~a : a|sign);
        int less=0, same=0;
        for(int j=0;j<w;++j) {
            if (!IS_FINITE(x[i-j*n])) {out[i]=NAN_F;return;}
            U64 raw=key_x[i-j*n];
            U64 b=(raw&mag_mask)==0 ? sign : (raw&sign ? ~raw : raw|sign);
            less+=b<pivot;
            same+=b==pivot;
        }
        float r=(float)less+0.5f*(float)(same+1);
        out[i]=NORM ? (w==1 ? 0.5f : (r-1.0f)/(float)(w-1)) : r;
        return;
    }
    float dx[12],dy[12];
    float x0=0.0f,y0=0.0f,sx=0.0f,sy=0.0f;
    for(int k=0;k<w;++k) {
        if(!IS_FINITE(x[i-k*n]) || (CORR && !IS_FINITE(y[i-k*n]))) {
            out[i]=NAN_F;return;
        }
        DIST_X
        if(CORR) { DIST_Y }
    }
    sx/=(float)w;
    sy/=(float)w;
    // 对 10^-19 量级的离差直接平方会在部分 GPU 上变成零。
    // 先用最大离差变换单位，相关系数与均值/标准差均不随单位改变。
    float scale_x=0.0f,scale_y=0.0f;
    for (int k=0;k<w;++k) {
        float ax=dx[k]-sx;
        if(ax<0) ax=-ax;
        if(ax>scale_x) scale_x=ax;
        if(CORR) {
            float ay=dy[k]-sy;
            if(ay<0) ay=-ay;
            if(ay>scale_y) scale_y=ay;
        }
    }
    if(scale_x==0 || (CORR && scale_y==0)) {out[i]=NAN_F;return;}
    float xx=0.0f,xy=0.0f,yy=0.0f;
    for(int k=0;k<w;++k) {
        float a=(dx[k]-sx)/scale_x;
        xx+=a*a;
        if(CORR) {
            float b=(dy[k]-sy)/scale_y;
            xy+=a*b;
            yy+=b*b;
        }
    }
    if(CORR) out[i]=xx>0.0f && yy>0.0f ? xy/SQRT(xx)/SQRT(yy) : NAN_F;
    else out[i]=xx>0.0f ? ((x0+sx)/scale_x)/SQRT(xx/(float)(w-DDOF)) : NAN_F;
""".replace("DIST_X", _distance("x")).replace("DIST_Y", _distance("y"))


def rank_difference(node):
    return node.op == "subtract" and all(a.op == "gpu_cs_pct_rank" for a in node.args)


def usable(node, depth=0):
    if depth > 6:
        return False
    if node.op in ("field", "constant"):
        return True
    if rank_difference(node):
        return depth == 0
    if _ratio(node) is not None:
        return usable(node.args[0], depth + 1)
    p = dict(node.params)
    if node.op == "abs" or (node.op == "log" and depth == 0):
        return usable(node.args[0], depth + 1)
    if node.op == "ts_delay":
        return p["periods"] >= 0 and usable(node.args[0], depth + 1)
    if node.op == "ts_mean":
        return (
            node.args[0].op == "field"
            and dict(node.args[0].params)["value"] == "amount"
            and p["window"] <= 32
            and p.get("min_periods", p["window"]) == p["window"]
        )
    return node.op in ("add", "subtract", "multiply", "divide") and all(
        usable(child, depth + 1) for child in node.args
    )


def short_ir(root, lowerer):
    """仅替换作为完整信号的短窗均值/标准差，保留正负号及相同回看窗口。"""
    node = root.args[0] if root.op == "negate" else root
    if node.op != "divide":
        return root
    mean, std = node.args
    if (
        mean.op != "ts_mean"
        or std.op != "ts_std"
        or mean.args[0].digest != std.args[0].digest
    ):
        return root
    p = dict(std.params)
    w = p["window"]
    if (
        not 1 < w <= 12
        or w <= p.get("ddof", 1)
        or w != dict(mean.params)["window"]
        or not usable(std.args[0])
    ):
        return root
    value = lowerer._make("gpu_signal_ir", std.args, std.params)
    return value if node is root else lowerer._make("negate", (value,), ())


class KeyWindows:
    def __init__(self, backend, keys):
        self.keys = keys
        self.mx = mx = backend.mx
        self.stream = backend.stream
        cuda = backend.platform == "cuda"
        make = mx.fast.cuda_kernel if cuda else mx.fast.metal_kernel
        code = _WINDOW.replace(
            "U64", "unsigned long long" if cuda else "ulong"
        ).replace("I64", "long long" if cuda else "long")
        self.kernel = make(
            name="ash_key_window",
            input_names=["x", "y", "key_x", "key_y", "shape_in"],
            output_names=["out"],
            source=source(
                code.replace(
                    "AS_FLOAT", "__uint_as_float" if cuda else "as_type<float>"
                ),
                backend.platform,
            ),
        )

    def apply(self, node, inputs):
        rank = node.op == "ts_rank"
        corr = node.op == "ts_corr"
        if not (rank or corr or node.op == "gpu_signal_ir"):
            return None
        p = dict(node.params)
        w = p["window"]
        if w > (128 if rank else 12) or not all(usable(a) for a in node.args):
            return None
        if rank and node.args[0].op == "field":
            return None
        mx = self.mx
        x, y = inputs[0][0], inputs[-1][0]

        def raw(child):
            return self.keys.bits(child.args[0] if child.op == "log" else child)

        a = raw(node.args[0])
        b = raw(node.args[-1]) if corr else a
        return self.kernel(
            inputs=[x, y, a, b, mx.array([x.size, x.shape[1], w])],
            template=[
                ("RANK", int(rank)),
                ("LOG_X", int(node.args[0].op == "log")),
                ("LOG_Y", int(node.args[-1].op == "log")),
                ("CORR", int(corr)),
                ("DDOF", int(p.get("ddof", 1))),
                ("NORM", int(p.get("normalize", False))),
            ],
            grid=(x.size, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[mx.float32],
            stream=self.stream,
        )[0]
