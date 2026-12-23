const { withMainApplication } = require('expo/config-plugins');

// onnxruntime-react-native Gradle projesi eklenir ama paketi otomatik baglanmaz.
const PACKAGE_LINE = 'add(ai.onnxruntime.reactnative.OnnxruntimePackage())';
const ANCHOR = 'PackageList(this).packages.apply {';

module.exports = (config) =>
  withMainApplication(config, (mod) => {
    const src = mod.modResults.contents;
    if (!src.includes(PACKAGE_LINE)) {
      if (!src.includes(ANCHOR)) {
        throw new Error('MainApplication icinde PackageList satiri bulunamadi.');
      }
      mod.modResults.contents = src.replace(ANCHOR, `${ANCHOR}\n          ${PACKAGE_LINE}`);
    }
    return mod;
  });
