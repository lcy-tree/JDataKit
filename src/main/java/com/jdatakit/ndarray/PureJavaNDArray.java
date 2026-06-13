package com.jdatakit.ndarray;

import java.util.Arrays;
import java.util.StringJoiner;

/**
 * Pure Java fallback implementation of NDArray.
 * Used when native library is not available.
 * Performance is lower but functionality is identical.
 */
public class PureJavaNDArray {
    private double[] data;
    private int[] shape;
    private int[] strides;
    private int ndim;
    private int size;

    public PureJavaNDArray(double[] data, int ndim, int[] shape) {
        this.data = data.clone();
        this.ndim = ndim;
        this.shape = shape.clone();
        this.strides = computeStrides(shape);
        this.size = data.length;
    }

    private static int[] computeStrides(int[] shape) {
        int[] s = new int[shape.length];
        if (shape.length == 0) return s;
        s[shape.length - 1] = 1;
        for (int i = shape.length - 2; i >= 0; i--)
            s[i] = s[i + 1] * shape[i + 1];
        return s;
    }

    private static int computeSize(int[] shape) {
        int s = 1;
        for (int d : shape) s *= d;
        return s;
    }

    /* ===== Factory ===== */
    public static PureJavaNDArray zeros(int... shape) {
        return new PureJavaNDArray(new double[computeSize(shape)], shape.length, shape);
    }
    public static PureJavaNDArray ones(int... shape) {
        int sz = computeSize(shape);
        double[] d = new double[sz];
        Arrays.fill(d, 1.0);
        return new PureJavaNDArray(d, shape.length, shape);
    }
    public static PureJavaNDArray fromData(double[] data, int... shape) {
        return new PureJavaNDArray(data, shape.length, shape);
    }
    public static PureJavaNDArray arange(double start, double stop, double step) {
        int sz = (int)Math.ceil((stop - start) / step);
        if (sz < 0) sz = 0;
        double[] d = new double[sz];
        for (int i = 0; i < sz; i++) d[i] = start + i * step;
        return new PureJavaNDArray(d, 1, new int[]{sz});
    }
    public static PureJavaNDArray linspace(double start, double stop, int num) {
        double[] d = new double[num];
        if (num == 1) { d[0] = start; }
        else { double step = (stop - start) / (num - 1); for (int i = 0; i < num; i++) d[i] = start + i * step; }
        return new PureJavaNDArray(d, 1, new int[]{num});
    }
    public static PureJavaNDArray eye(int n) {
        double[] d = new double[n * n];
        for (int i = 0; i < n; i++) d[i * n + i] = 1.0;
        return new PureJavaNDArray(d, 2, new int[]{n, n});
    }

    /* ===== Accessors ===== */
    public double[] data() { return data.clone(); }
    public int[] shape() { return shape.clone(); }
    public int ndim() { return ndim; }
    public int size() { return size; }
    public double get(int... idx) {
        int fi = 0;
        for (int i = 0; i < idx.length; i++) fi += idx[i] * strides[i];
        return data[fi];
    }

    /* ===== Arithmetic ===== */
    private PureJavaNDArray binaryOp(PureJavaNDArray other, DoubleBinaryOp op) {
        // Simple broadcasting for same-shape or scalar
        if (other.size == 1) {
            double[] r = new double[size];
            for (int i = 0; i < size; i++) r[i] = op.apply(data[i], other.data[0]);
            return new PureJavaNDArray(r, ndim, shape);
        }
        double[] r = new double[size];
        for (int i = 0; i < size; i++) r[i] = op.apply(data[i], other.data[i]);
        return new PureJavaNDArray(r, ndim, shape);
    }

    interface DoubleBinaryOp { double apply(double a, double b); }
    interface DoubleUnaryOp { double apply(double a); }

    public PureJavaNDArray add(PureJavaNDArray o) { return binaryOp(o, (a,b)->a+b); }
    public PureJavaNDArray sub(PureJavaNDArray o) { return binaryOp(o, (a,b)->a-b); }
    public PureJavaNDArray mul(PureJavaNDArray o) { return binaryOp(o, (a,b)->a*b); }
    public PureJavaNDArray div(PureJavaNDArray o) { return binaryOp(o, (a,b)->b!=0?a/b:Double.NaN); }
    public PureJavaNDArray pow(PureJavaNDArray o) { return binaryOp(o, Math::pow); }

    public PureJavaNDArray add(double s) { return binaryOp(new PureJavaNDArray(new double[]{s},1,new int[]{1}), (a,b)->a+b); }
    public PureJavaNDArray sub(double s) { return add(-s); }
    public PureJavaNDArray mul(double s) { return binaryOp(new PureJavaNDArray(new double[]{s},1,new int[]{1}), (a,b)->a*b); }
    public PureJavaNDArray div(double s) { return mul(1.0/s); }

    private PureJavaNDArray unaryOp(DoubleUnaryOp op) {
        double[] r = new double[size];
        for (int i = 0; i < size; i++) r[i] = op.apply(data[i]);
        return new PureJavaNDArray(r, ndim, shape);
    }

    public PureJavaNDArray abs()  { return unaryOp(Math::abs); }
    public PureJavaNDArray sqrt() { return unaryOp(Math::sqrt); }
    public PureJavaNDArray exp()  { return unaryOp(Math::exp); }
    public PureJavaNDArray log()  { return unaryOp(Math::log); }
    public PureJavaNDArray sin()  { return unaryOp(Math::sin); }
    public PureJavaNDArray cos()  { return unaryOp(Math::cos); }
    public PureJavaNDArray tan()  { return unaryOp(Math::tan); }

    /* ===== Reductions ===== */
    public double sum() { double s=0; for(double v:data) s+=v; return s; }
    public double mean() { return sum()/size; }
    public double min() { double m=Double.MAX_VALUE; for(double v:data) if(v<m) m=v; return m; }
    public double max() { double m=-Double.MAX_VALUE; for(double v:data) if(v>m) m=v; return m; }
    public double std() { double m=mean(); double s=0; for(double v:data) s+=(v-m)*(v-m); return Math.sqrt(s/size); }
    public double var() { double m=mean(); double s=0; for(double v:data) s+=(v-m)*(v-m); return s/size; }
    public int argmin() { int idx=0; for(int i=1;i<size;i++) if(data[i]<data[idx]) idx=i; return idx; }
    public int argmax() { int idx=0; for(int i=1;i<size;i++) if(data[i]>data[idx]) idx=i; return idx; }

    /* ===== Matmul ===== */
    public PureJavaNDArray dot(PureJavaNDArray other) {
        if (ndim == 1 && other.ndim == 1 && size == other.size) {
            double s = 0;
            for (int i = 0; i < size; i++) s += data[i] * other.data[i];
            return new PureJavaNDArray(new double[]{s}, 1, new int[]{1});
        }
        int m = shape[ndim-2], k = shape[ndim-1], n = other.shape[other.ndim-1];
        double[] r = new double[m*n];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) {
                double s = 0;
                for (int p = 0; p < k; p++) s += data[i*k+p] * other.data[p*n+j];
                r[i*n+j] = s;
            }
        return new PureJavaNDArray(r, 2, new int[]{m,n});
    }

    /* ===== Transpose/Reshape ===== */
    public PureJavaNDArray transpose() {
        if (ndim < 2) return new PureJavaNDArray(data.clone(), ndim, shape);
        int[] ns = new int[ndim];
        for (int i = 0; i < ndim; i++) ns[i] = shape[ndim-1-i];
        double[] r = new double[size];
        int[] nstrides = computeStrides(ns);
        for (int i = 0; i < size; i++) {
            int tmp = i, src = 0;
            for (int d = ndim-1; d >= 0; d--) {
                int coord = tmp % ns[d]; tmp /= ns[d];
                src += coord * strides[ndim-1-d];
            }
            r[i] = data[src];
        }
        return new PureJavaNDArray(r, ndim, ns);
    }

    public PureJavaNDArray reshape(int... ns) {
        return new PureJavaNDArray(data.clone(), ns.length, ns);
    }

    public PureJavaNDArray flatten() {
        return new PureJavaNDArray(data.clone(), 1, new int[]{size});
    }

    /* ===== Sort ===== */
    public PureJavaNDArray sort() {
        double[] r = data.clone();
        Arrays.sort(r);
        return new PureJavaNDArray(r, ndim, shape);
    }

    /* ===== Clip ===== */
    public PureJavaNDArray clip(double lo, double hi) {
        double[] r = new double[size];
        for (int i = 0; i < size; i++) r[i] = Math.max(lo, Math.min(hi, data[i]));
        return new PureJavaNDArray(r, ndim, shape);
    }

    /* ===== Cumsum ===== */
    public PureJavaNDArray cumsum() {
        double[] r = data.clone();
        for (int i = 1; i < size; i++) r[i] += r[i-1];
        return new PureJavaNDArray(r, ndim, shape);
    }

    /* ===== Display ===== */
    public void print() {
        System.out.println(formatArray());
    }

    private String formatArray() {
        if (ndim == 1) {
            StringBuilder sb = new StringBuilder("[");
            for (int i = 0; i < size; i++) {
                if (i > 0) sb.append(", ");
                sb.append(fmt(data[i]));
            }
            sb.append("]");
            return sb.toString();
        }
        if (ndim == 2) {
            int rows = shape[0], cols = shape[1];
            StringBuilder sb = new StringBuilder("[");
            for (int i = 0; i < rows; i++) {
                if (i > 0) sb.append(" ");
                sb.append("[");
                for (int j = 0; j < cols; j++) {
                    if (j > 0) sb.append(", ");
                    sb.append(fmt(data[i*cols+j]));
                }
                sb.append("]");
                if (i < rows-1) sb.append("\n");
            }
            sb.append("]");
            return sb.toString();
        }
        return "Array(shape=" + Arrays.toString(shape) + ")";
    }

    private String fmt(double v) {
        if (v == (long)v && !Double.isInfinite(v)) return String.valueOf((long)v);
        return String.format("%.4f", v);
    }

    @Override
    public String toString() {
        return "PureJavaNDArray(shape=" + Arrays.toString(shape) + ", size=" + size + ")";
    }
}
