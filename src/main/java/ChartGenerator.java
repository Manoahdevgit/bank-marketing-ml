import weka.classifiers.evaluation.ThresholdCurve;
import weka.core.Instances;

import javax.imageio.ImageIO;
import java.awt.*;
import java.awt.geom.Path2D;
import java.awt.image.BufferedImage;
import java.io.File;
import java.io.IOException;
import java.util.Map;

public class ChartGenerator {

    static final Color BG = Color.WHITE;
    static final Color TXT = new Color(33, 37, 41);
    static final Color GRID = new Color(225, 228, 232);
    static final Color C_BLUE = new Color(41, 128, 185);
    static final Color C_ORANGE = new Color(230, 126, 34);
    static final Color C_GREEN = new Color(39, 174, 96);
    static final Color C_RED = new Color(192, 57, 43);
    static final Color C_PURPLE = new Color(142, 68, 173);

    public static void saveClassDistributionChart(String filePath, int countNo, int countYes) throws IOException {
        int w = 800, h = 520;
        BufferedImage img = new BufferedImage(w, h, BufferedImage.TYPE_INT_RGB);
        Graphics2D g2 = setup(img, w, h);

        drawTitle(g2, "Target Class Distribution (n = " + (countNo + countYes) + ")", w);

        int ml = 110, mr = 60, mt = 80, mb = 90;
        int pw = w - ml - mr;
        int ph = h - mt - mb;
        int maxVal = 45000;

        drawGrid(g2, ml, mt, pw, ph, maxVal, 5, false);

        int[] counts = {countNo, countYes};
        String[] labels = {"No (Did Not Subscribe)", "Yes (Subscribed)"};
        Color[] cols = {C_BLUE, C_ORANGE};
        double total = countNo + countYes;

        int barW = 140;
        for (int i=0; i<2; i++) {
            int cx = ml + (pw / 4) * (2 * i + 1);
            int bh = (int) ((counts[i] / (double) maxVal) * ph);
            int x = cx - barW / 2;
            int y = mt + ph - bh;

            g2.setColor(cols[i]);
            g2.fillRect(x, y, barW, bh);

            g2.setColor(TXT);
            g2.setFont(new Font("SansSerif", Font.BOLD, 14));
            String str = String.format("%,d (%.1f%%)", counts[i], 100.0 * counts[i] / total);
            drawCentered(g2, str, cx, y - 10);
            drawCentered(g2, labels[i], cx, mt + ph + 30);
        }

        g2.dispose();
        ImageIO.write(img, "png", new File(filePath));
    }

    public static void saveCategoryRateChart(String filePath, String title, String xLabel, Map<String, Double> rates) throws IOException {
        int w = 850, h = 520;
        BufferedImage img = new BufferedImage(w, h, BufferedImage.TYPE_INT_RGB);
        Graphics2D g2 = setup(img, w, h);

        drawTitle(g2, title, w);

        int ml = 100, mr = 50, mt = 80, mb = 100;
        int pw = w - ml - mr;
        int ph = h - mt - mb;
        double maxVal = 80.0;

        drawGrid(g2, ml, mt, pw, ph, maxVal, 4, true);

        int n = rates.size();
        int slotW = pw / n;
        int barW = Math.min(95, slotW - 30);
        int idx = 0;

        for (Map.Entry<String, Double> e : rates.entrySet()) {
            int cx = ml + slotW * idx + slotW / 2;
            int bh = (int) ((e.getValue() / maxVal) * ph);
            int x = cx - barW / 2;
            int y = mt + ph - bh;

            g2.setColor(e.getKey().equals("success") ? C_GREEN : C_BLUE);
            g2.fillRect(x, y, barW, bh);

            g2.setColor(TXT);
            g2.setFont(new Font("SansSerif", Font.BOLD, 14));
            drawCentered(g2, String.format("%.1f%%", e.getValue()), cx, y - 8);
            drawCentered(g2, e.getKey(), cx, mt + ph + 28);
            idx++;
        }

        g2.setFont(new Font("SansSerif", Font.BOLD, 14));
        drawCentered(g2, xLabel, ml + pw / 2, h - 25);

        g2.dispose();
        ImageIO.write(img, "png", new File(filePath));
    }

    public static void saveModelComparisonChart(String filePath, String[] models,
                                                double[] acc, double[] prec, double[] rec,
                                                double[] f1, double[] auc) throws IOException {
        int w = 1050, h = 580;
        BufferedImage img = new BufferedImage(w, h, BufferedImage.TYPE_INT_RGB);
        Graphics2D g2 = setup(img, w, h);

        drawTitle(g2, "Model Performance Comparison on Held-Out Test Set (20%)", w);

        int ml = 90, mr = 40, mt = 105, mb = 95;
        int pw = w - ml - mr;
        int ph = h - mt - mb;

        drawGrid(g2, ml, mt, pw, ph, 1.0, 5, false);

        String[] names = {"Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"};
        Color[] cols = {C_BLUE, C_ORANGE, C_GREEN, C_RED, C_PURPLE};

        int lx = ml + 120;
        for (int m=0; m<names.length; m++) {
            g2.setColor(cols[m]);
            g2.fillRect(lx + m * 155, 58, 16, 16);
            g2.setColor(TXT);
            g2.setFont(new Font("SansSerif", Font.BOLD, 13));
            g2.drawString(names[m], lx + m * 155 + 22, 71);
        }

        int groupW = pw / models.length;
        int barW = 24;

        for (int i=0; i<models.length; i++) {
            double[] vals = {acc[i], prec[i], rec[i], f1[i], auc[i]};
            int startX = ml + i * groupW + (groupW - barW * 5) / 2;

            for (int m=0; m<5; m++) {
                int bh = (int) (vals[m] * ph);
                int x = startX + m * barW;
                int y = mt + ph - bh;
                g2.setColor(cols[m]);
                g2.fillRect(x, y, barW - 2, bh);
            }

            g2.setColor(TXT);
            g2.setFont(new Font("SansSerif", Font.BOLD, 13));
            drawCentered(g2, models[i], ml + i * groupW + groupW / 2, mt + ph + 30);
        }

        g2.dispose();
        ImageIO.write(img, "png", new File(filePath));
    }

    public static void saveRocCurveChart(String filePath,
                                         Instances lrCurve, double lrAuc,
                                         Instances rfCurve, double rfAuc,
                                         Instances rfNoDurCurve, double rfNoDurAuc) throws IOException {
        int w = 820, h = 620;
        BufferedImage img = new BufferedImage(w, h, BufferedImage.TYPE_INT_RGB);
        Graphics2D g2 = setup(img, w, h);

        drawTitle(g2, "ROC Curve Comparison (Test Set)", w);

        int ml = 95, mr = 50, mt = 75, mb = 85;
        int pw = w - ml - mr;
        int ph = h - mt - mb;

        drawGrid(g2, ml, mt, pw, ph, 1.0, 5, false);

        g2.setFont(new Font("SansSerif", Font.PLAIN, 12));
        for (int i=0; i<=5; i++) {
            double val = i * 0.2;
            int x = ml + (int) (val * pw);
            g2.setColor(GRID);
            g2.drawLine(x, mt, x, mt + ph);
            g2.setColor(TXT);
            drawCentered(g2, String.format("%.1f", val), x, mt + ph + 22);
        }
        g2.setFont(new Font("SansSerif", Font.BOLD, 14));
        drawCentered(g2, "False Positive Rate (1 - Specificity)", ml + pw / 2, h - 25);

        g2.setColor(Color.GRAY);
        g2.setStroke(new BasicStroke(1.5f, BasicStroke.CAP_BUTT, BasicStroke.JOIN_BEVEL, 0, new float[]{6}, 0));
        g2.drawLine(ml, mt + ph, ml + pw, mt);

        g2.setStroke(new BasicStroke(2.8f));
        drawCurve(g2, lrCurve, C_BLUE, ml, mt, pw, ph);
        drawCurve(g2, rfCurve, C_GREEN, ml, mt, pw, ph);
        drawCurve(g2, rfNoDurCurve, C_ORANGE, ml, mt, pw, ph);

        int bx = ml + pw - 330;
        int by = mt + ph - 135;
        g2.setColor(new Color(250, 250, 250));
        g2.fillRect(bx, by, 315, 115);
        g2.setColor(Color.LIGHT_GRAY);
        g2.setStroke(new BasicStroke(1.0f));
        g2.drawRect(bx, by, 315, 115);

        legendLine(g2, bx + 15, by + 25, C_GREEN, String.format("Random Forest (AUC = %.4f)", rfAuc));
        legendLine(g2, bx + 15, by + 52, C_BLUE, String.format("Logistic Regression (AUC = %.4f)", lrAuc));
        legendLine(g2, bx + 15, by + 79, C_ORANGE, String.format("RF w/o 'duration' (AUC = %.4f)", rfNoDurAuc));
        legendLine(g2, bx + 15, by + 102, Color.GRAY, "Random Guess (AUC = 0.5000)");

        g2.dispose();
        ImageIO.write(img, "png", new File(filePath));
    }

    static void drawCurve(Graphics2D g2, Instances curve, Color col, int ml, int mt, int pw, int ph) {
        int fp = curve.attribute(ThresholdCurve.FP_RATE_NAME).index();
        int tp = curve.attribute(ThresholdCurve.TP_RATE_NAME).index();

        Path2D path = new Path2D.Double();
        for (int i=0; i<curve.numInstances(); i++) {
            double fpr = curve.instance(i).value(fp);
            double tpr = curve.instance(i).value(tp);
            double x = ml + fpr * pw;
            double y = mt + ph - tpr * ph;
            if (i == 0) path.moveTo(x, y);
            else path.lineTo(x, y);
        }
        g2.setColor(col);
        g2.draw(path);
    }

    static Graphics2D setup(BufferedImage img, int w, int h) {
        Graphics2D g2 = img.createGraphics();
        g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
        g2.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING, RenderingHints.VALUE_TEXT_ANTIALIAS_ON);
        g2.setColor(BG);
        g2.fillRect(0, 0, w, h);
        return g2;
    }

    static void drawTitle(Graphics2D g2, String title, int w) {
        g2.setColor(TXT);
        g2.setFont(new Font("SansSerif", Font.BOLD, 18));
        drawCentered(g2, title, w / 2, 36);
    }

    static void drawGrid(Graphics2D g2, int ml, int mt, int pw, int ph, double maxVal, int steps, boolean isPct) {
        g2.setFont(new Font("SansSerif", Font.PLAIN, 12));
        for (int i=0; i<=steps; i++) {
            double val = (maxVal / steps) * i;
            int y = mt + ph - (int) ((val / maxVal) * ph);
            g2.setColor(GRID);
            g2.drawLine(ml, y, ml + pw, y);

            g2.setColor(TXT);
            String label = isPct ? String.format("%.0f%%", val)
                    : (maxVal <= 1.0 ? String.format("%.1f", val) : String.format("%,.0f", val));
            FontMetrics fm = g2.getFontMetrics();
            g2.drawString(label, ml - fm.stringWidth(label) - 10, y + 4);
        }
        g2.setColor(TXT);
        g2.drawLine(ml, mt, ml, mt + ph);
        g2.drawLine(ml, mt + ph, ml + pw, mt + ph);
    }

    static void legendLine(Graphics2D g2, int x, int y, Color col, String txt) {
        g2.setColor(col);
        g2.setStroke(new BasicStroke(2.5f));
        g2.drawLine(x, y - 4, x + 24, y - 4);
        g2.setColor(TXT);
        g2.setFont(new Font("SansSerif", Font.PLAIN, 13));
        g2.drawString(txt, x + 32, y);
    }

    static void drawCentered(Graphics2D g2, String txt, int cx, int y) {
        FontMetrics fm = g2.getFontMetrics();
        g2.drawString(txt, cx - fm.stringWidth(txt) / 2, y);
    }
}