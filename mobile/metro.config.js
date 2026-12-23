const { getDefaultConfig } = require('expo/metro-config');

const config = getDefaultConfig(__dirname);
// Nicemlenmis UniXcoder modeli uygulamaya varlik olarak gomulur.
config.resolver.assetExts.push('onnx');

module.exports = config;
