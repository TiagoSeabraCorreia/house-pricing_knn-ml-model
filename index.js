require('@tensorflow/tfjs-node');
const tf = require('@tensorflow/tfjs');
const loadCSV = require('./load-csv');

let { features, labels, testFeatures, testLabels } = loadCSV('kc_house_data.csv', {
  shuffle: true,
  splitTest: 10,
  dataColumns: ['lat', 'long', 'sqft_lot', 'sqft_living'],
  labelColumns: ['price']
});

features = tf.tensor(features);
labels = tf.tensor(labels).reshape([-1, 1]);


function knn(features, labels, predictionPoint, k) {
  const { mean, variance } = tf.moments(features, 0);
  const scaledFeatures = features.sub(mean).div(variance.pow(0.5));
  const scaledPrediction = predictionPoint.sub(mean).div(variance.pow(0.5));

  return scaledFeatures
    .sub(scaledPrediction)
    .pow(2)
    .sum(1)
    .pow(0.5)
    .expandDims(1)
    .concat(labels, 1)
    .unstack()
    .sort((a, b) => a.get(0) - b.get(0))
    .slice(0, k)
    .reduce((acc, pair) => acc + pair.get(1), 0) / k;
}

testFeatures.forEach((predictionPoint, i) => {
  const result = knn(features, labels, tf.tensor(predictionPoint), 10);
  const actual = testLabels[i][0];
  const err = ((actual - result) / actual) * 100;

  console.log(`Guess: ${result.toFixed(2)}, Actual: ${actual}, Error: ${err.toFixed(2)}%`);
});
