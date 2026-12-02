import weka.classifiers.Classifier;
import weka.classifiers.CostMatrix;
import weka.classifiers.Evaluation;
import weka.classifiers.evaluation.ThresholdCurve;
import weka.classifiers.functions.Logistic;
import weka.classifiers.meta.CostSensitiveClassifier;
import weka.classifiers.meta.FilteredClassifier;
import weka.classifiers.trees.RandomForest;
import weka.core.Attribute;
import weka.core.Instance;
import weka.core.Instances;
import weka.core.converters.CSVLoader;
import weka.filters.Filter;
import weka.filters.MultiFilter;
import weka.filters.unsupervised.attribute.NominalToBinary;
import weka.filters.unsupervised.attribute.Remove;
import weka.filters.unsupervised.attribute.Standardize;

import java.io.File;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Random;

public class BankMarketingML {

    static String path = "data/bank-full.csv";
    static String outDir = "output";
    static int seed = 42;

    public static void main(String[] args) throws Exception {
        new File(outDir).mkdirs();

        CSVLoader loader = new CSVLoader();
        loader.setSource(new File(path));
        loader.setFieldSeparator(";");
        loader.setEnclosureCharacters("\"");

        Instances data = loader.getDataSet();
        data.setClassIndex(data.numAttributes() - 1);

        int yesIdx = data.classAttribute().indexOfValue("yes");
        int noIdx = 1 - yesIdx;

        runEDA(data, yesIdx, noIdx);

        Instances shuffled = new Instances(data);
        shuffled.randomize(new Random(seed));
        shuffled.stratify(5);
        Instances train = shuffled.trainCV(5, 0);
        Instances test = shuffled.testCV(5, 0);

        System.out.println("\nTrain/Test Split (80/20):");
        System.out.println("Train size: " + train.numInstances());
        System.out.println("Test size: " + test.numInstances());

        MultiFilter mf1 = new MultiFilter();
        mf1.setFilters(new Filter[]{new NominalToBinary(), new Standardize()});

        Logistic lrBase = new Logistic();
        lrBase.setRidge(1e-4);
        FilteredClassifier lr = new FilteredClassifier();
        lr.setFilter(mf1);
        lr.setClassifier(lrBase);

        Logistic lrWeightedBase = new Logistic();
        lrWeightedBase.setRidge(1e-4);
        MultiFilter mf2 = new MultiFilter();
        mf2.setFilters(new Filter[]{new NominalToBinary(), new Standardize()});
        FilteredClassifier lrPipe = new FilteredClassifier();
        lrPipe.setFilter(mf2);
        lrPipe.setClassifier(lrWeightedBase);
        Classifier lrWeighted = makeCostSensitive(lrPipe, noIdx, yesIdx, 7.5);

        RandomForest rf = new RandomForest();
        rf.setNumIterations(200);
        rf.setSeed(seed);

        RandomForest rfWeightedBase = new RandomForest();
        rfWeightedBase.setNumIterations(200);
        rfWeightedBase.setSeed(seed);
        Classifier rfWeighted = makeCostSensitive(rfWeightedBase, noIdx, yesIdx, 7.5);

        Remove rm = new Remove();
        rm.setAttributeIndices("12");
        RandomForest rfNoDurBase = new RandomForest();
        rfNoDurBase.setNumIterations(200);
        rfNoDurBase.setSeed(seed);
        FilteredClassifier rfNoDur = new FilteredClassifier();
        rfNoDur.setFilter(rm);
        rfNoDur.setClassifier(rfNoDurBase);

        System.out.println("\n--- Test Set Results (" + test.numInstances() + " rows) ---");
        System.out.printf("%-32s | %8s | %9s | %8s | %8s | %8s%n",
                "Model", "Acc", "Prec", "Recall", "F1", "AUC");
        System.out.println("--------------------------------------------------------------------------------------");

        Evaluation evalLR = evalModel("Logistic Regression", lr, train, test, yesIdx);
        Evaluation evalLRW = evalModel("Logistic Reg (Weighted)", lrWeighted, train, test, yesIdx);
        Evaluation evalRF = evalModel("Random Forest (200 trees)", rf, train, test, yesIdx);
        Evaluation evalRFW = evalModel("Random Forest (Weighted)", rfWeighted, train, test, yesIdx);
        Evaluation evalRFNoDur = evalModel("Random Forest (No duration)", rfNoDur, train, test, yesIdx);

        System.out.println("\nConfusion Matrix - Logistic Regression:");
        System.out.println(evalLR.toMatrixString());
        System.out.println("Confusion Matrix - Random Forest:");
        System.out.println(evalRF.toMatrixString());
        System.out.println("Confusion Matrix - Weighted Random Forest:");
        System.out.println(evalRFW.toMatrixString());

        System.out.println("--- 5-Fold Cross Validation ---");
        crossVal("Logistic Regression CV", lr, data, yesIdx);
        crossVal("Random Forest CV", rf, data, yesIdx);

        ChartGenerator.saveModelComparisonChart(
                outDir + "/fig3_model_comparison.png",
                new String[]{"Logistic Reg", "LR (Weighted)", "Random Forest", "RF (Weighted)", "RF (No Duration)"},
                new double[]{evalLR.pctCorrect()/100.0, evalLRW.pctCorrect()/100.0, evalRF.pctCorrect()/100.0, evalRFW.pctCorrect()/100.0, evalRFNoDur.pctCorrect()/100.0},
                new double[]{evalLR.precision(yesIdx), evalLRW.precision(yesIdx), evalRF.precision(yesIdx), evalRFW.precision(yesIdx), evalRFNoDur.precision(yesIdx)},
                new double[]{evalLR.recall(yesIdx), evalLRW.recall(yesIdx), evalRF.recall(yesIdx), evalRFW.recall(yesIdx), evalRFNoDur.recall(yesIdx)},
                new double[]{evalLR.fMeasure(yesIdx), evalLRW.fMeasure(yesIdx), evalRF.fMeasure(yesIdx), evalRFW.fMeasure(yesIdx), evalRFNoDur.fMeasure(yesIdx)},
                new double[]{evalLR.areaUnderROC(yesIdx), evalLRW.areaUnderROC(yesIdx), evalRF.areaUnderROC(yesIdx), evalRFW.areaUnderROC(yesIdx), evalRFNoDur.areaUnderROC(yesIdx)}
        );

        ThresholdCurve tc = new ThresholdCurve();
        Instances c1 = tc.getCurve(evalLR.predictions(), yesIdx);
        Instances c2 = tc.getCurve(evalRF.predictions(), yesIdx);
        Instances c3 = tc.getCurve(evalRFNoDur.predictions(), yesIdx);

        ChartGenerator.saveRocCurveChart(
                outDir + "/fig4_roc_curves.png",
                c1, evalLR.areaUnderROC(yesIdx),
                c2, evalRF.areaUnderROC(yesIdx),
                c3, evalRFNoDur.areaUnderROC(yesIdx)
        );

        System.out.println("\nFinished! Charts saved in ./" + outDir);
    }

    static void runEDA(Instances data, int yesIdx, int noIdx) throws Exception {
        System.out.println("Instances: " + data.numInstances());
        System.out.println("Features: " + (data.numAttributes() - 1));

        int missing = 0;
        for (int i=0; i<data.numInstances(); i++) {
            for (int j=0; j<data.numAttributes(); j++) {
                if (data.instance(i).isMissing(j)) missing++;
            }
        }
        System.out.println("Missing values: " + missing);

        int[] counts = data.attributeStats(data.classIndex()).nominalCounts;
        int noCount = counts[noIdx];
        int yesCount = counts[yesIdx];
        System.out.printf("no: %d (%.2f%%)%n", noCount, 100.0 * noCount / data.numInstances());
        System.out.printf("yes: %d (%.2f%%)%n", yesCount, 100.0 * yesCount / data.numInstances());

        System.out.println("\nNumeric Stats:");
        System.out.printf("%-12s | %10s | %10s | %10s | %10s%n", "Feature", "Mean", "StdDev", "Min", "Max");
        for (int i=0; i<data.numAttributes()-1; i++) {
            Attribute a = data.attribute(i);
            if (a.isNumeric()) {
                var s = data.attributeStats(i).numericStats;
                System.out.printf("%-12s | %10.2f | %10.2f | %10.2f | %10.2f%n",
                        a.name(), s.mean, s.stdDev, s.min, s.max);
            }
        }

        Attribute pout = data.attribute("poutcome");
        Map<String, Integer> totMap = new LinkedHashMap<>();
        Map<String, Integer> yesMap = new LinkedHashMap<>();
        for (int v=0; v<pout.numValues(); v++) {
            totMap.put(pout.value(v), 0);
            yesMap.put(pout.value(v), 0);
        }

        for (int i=0; i<data.numInstances(); i++) {
            Instance row = data.instance(i);
            String val = row.stringValue(pout);
            totMap.put(val, totMap.get(val) + 1);
            if ((int) row.classValue() == yesIdx) {
                yesMap.put(val, yesMap.get(val) + 1);
            }
        }

        System.out.println("\nSubscription rate by poutcome:");
        Map<String, Double> rates = new LinkedHashMap<>();
        for (String k : totMap.keySet()) {
            int t = totMap.get(k);
            int y = yesMap.get(k);
            double pct = 100.0 * y / t;
            rates.put(k, pct);
            System.out.printf("%-10s : %d / %d (%.2f%%)%n", k, y, t, pct);
        }

        ChartGenerator.saveClassDistributionChart(outDir + "/fig1_class_distribution.png", noCount, yesCount);
        ChartGenerator.saveCategoryRateChart(
                outDir + "/fig2_subscription_by_poutcome.png",
                "Term Deposit Subscription Rate by Previous Campaign Outcome",
                "Previous Outcome (poutcome)",
                rates
        );
    }

    static Classifier makeCostSensitive(Classifier base, int noIdx, int yesIdx, double weight) {
        CostMatrix cm = new CostMatrix(2);
        cm.setCell(noIdx, noIdx, 0.0);
        cm.setCell(yesIdx, yesIdx, 0.0);
        cm.setCell(noIdx, yesIdx, 1.0);
        cm.setCell(yesIdx, noIdx, weight);

        CostSensitiveClassifier csc = new CostSensitiveClassifier();
        csc.setCostMatrix(cm);
        csc.setMinimizeExpectedCost(true);
        csc.setClassifier(base);
        return csc;
    }

    static Evaluation evalModel(String name, Classifier clf, Instances train, Instances test, int yesIdx) throws Exception {
        clf.buildClassifier(train);
        Evaluation eval = new Evaluation(train);
        eval.evaluateModel(clf, test);

        System.out.printf("%-32s | %7.2f%% | %9.4f | %8.4f | %8.4f | %8.4f%n",
                name, eval.pctCorrect(), eval.precision(yesIdx), eval.recall(yesIdx), eval.fMeasure(yesIdx), eval.areaUnderROC(yesIdx));
        return eval;
    }

    static void crossVal(String name, Classifier clf, Instances data, int yesIdx) throws Exception {
        Evaluation cv = new Evaluation(data);
        cv.crossValidateModel(clf, data, 5, new Random(seed));
        System.out.printf("%-32s | Acc: %6.2f%% | Prec: %.4f | Rec: %.4f | F1: %.4f | AUC: %.4f%n",
                name, cv.pctCorrect(), cv.precision(yesIdx), cv.recall(yesIdx), cv.fMeasure(yesIdx), cv.areaUnderROC(yesIdx));
    }
}