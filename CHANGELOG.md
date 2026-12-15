# Changelog

## [0.5.1](https://github.com/Sette/hmc-torch/compare/hmc-torch-v0.5.0...hmc-torch-v0.5.1) (2026-12-15)


### Documentation

* **paper:** 📝 move manuscripts to hmc-phd and fix paper figures ([#134](https://github.com/Sette/hmc-torch/issues/134)) ([12612db](https://github.com/Sette/hmc-torch/commit/12612db04dbeddccef695f1546b1e27d185d558f))

## [0.5.0](https://github.com/Sette/hmc-torch/compare/hmc-torch-v0.4.1...hmc-torch-v0.5.0) (2026-12-05)


### Features

* **experiments:** ✨ run all project methods on frozen ESM-2 features ([#124](https://github.com/Sette/hmc-torch/issues/124)) ([#127](https://github.com/Sette/hmc-torch/issues/127)) ([693f5b8](https://github.com/Sette/hmc-torch/commit/693f5b83a3001c330fda63c85743eb9b8c5f74a2))

## [0.4.1](https://github.com/Sette/hmc-torch/compare/hmc-torch-v0.4.0...hmc-torch-v0.4.1) (2026-11-28)


### Bug Fixes

* **datasets:** 🐛 silence pylint 4 invalid-name on module flag ([ce16731](https://github.com/Sette/hmc-torch/commit/ce167314d7f33253c08c1b3657fa7594758e93f1))


### Documentation

* **specs:** 📝 point kbs esm-2 section to the esm-2 writing rule ([44c0ec3](https://github.com/Sette/hmc-torch/commit/44c0ec39785c48e0f39a403d5d32f48828c7b832))
* **specs:** 📝 record esm-2 phase 2 results, hp grid and writing rule ([09213d4](https://github.com/Sette/hmc-torch/commit/09213d448c152c39a269bec3e7faccf3e5c62b91))

## [0.4.0](https://github.com/Sette/hmc-torch/compare/hmc-torch-v0.3.0...hmc-torch-v0.4.0) (2026-11-27)


### Features

* **experiments:** ✨ add scripts for ESM-2 baselines and hyperparameter grid search ([b55a036](https://github.com/Sette/hmc-torch/commit/b55a03665b5785523307a6378ae622c1a75e8b73))
* **features:** ✨ add yeast ORF mapping and ORF-based protein features ([a3a8d90](https://github.com/Sette/hmc-torch/commit/a3a8d9038acda7d2a80ea1886d99c66f39525d95))
* **features:** ✨ add yeast ORF mapping and ORF-based protein features ([#97](https://github.com/Sette/hmc-torch/issues/97)) ([ce51f2c](https://github.com/Sette/hmc-torch/commit/ce51f2cdb64c1faed24555c43ee467ac6aac70d1))

## [0.3.0](https://github.com/Sette/hmc-torch/compare/hmc-torch-v0.2.0...hmc-torch-v0.3.0) (2026-11-24)


### Features

* **utils:** ✨ add ancestor_closure and build_r_matrix ([29774f6](https://github.com/Sette/hmc-torch/commit/29774f6514886d5936eac6deba445ef964c126e0))


### Documentation

* **claude:** 📝 document the C-HMCNN license rule and build_r_matrix ([db106e1](https://github.com/Sette/hmc-torch/commit/db106e165c2dfd5a76497afe101d9efd18201b36))

## [0.2.0](https://github.com/Sette/hmc-torch/compare/hmc-torch-v0.1.1...hmc-torch-v0.2.0) (2026-11-16)


### Features

* **datasets:** ✨ consolidate local branches into dev ([9c3c880](https://github.com/Sette/hmc-torch/commit/9c3c88058c04249bd39aaf85831954cfbbd5991a))
* **datasets:** ✨ cross-domain experiments, ARFF validation holdout and dev CI ([#82](https://github.com/Sette/hmc-torch/issues/82)) ([3e4a3bc](https://github.com/Sette/hmc-torch/commit/3e4a3bc373a72ae02a50a527bfd2e3e734d89774))
* **experiments:** ✨ add epoch-selection control to the protocol ([03bfdf9](https://github.com/Sette/hmc-torch/commit/03bfdf99b41649d8b86f136d8665540e680ac522))
* **experiments:** ✨ add epoch-selection control to the protocol ([2f503d8](https://github.com/Sette/hmc-torch/commit/2f503d8b499c930620b929b856ce067384cc9194))
* **experiments:** ✨ measure dense vs sparse R reconciliation memory ([663892f](https://github.com/Sette/hmc-torch/commit/663892ff508e29399030fb136b54a4619e47da9f))
* **experiments:** ✨ paired evaluation of H-MLCL+H-KNN with random-prototype control ([a6ddd02](https://github.com/Sette/hmc-torch/commit/a6ddd021966c5dbc614a962be3bd7f0700ae9499))
* **experiments:** ✨ paired evaluation of H-MLCL+H-KNN with random-prototype control ([0cba69f](https://github.com/Sette/hmc-torch/commit/0cba69fac6d3f507770831c1422d2ea87de6156e))


### Bug Fixes

* **release:** 🐛 point the manifest back to the last tagged release ([eb17b39](https://github.com/Sette/hmc-torch/commit/eb17b39c5d9f93cecc6dc689141eb2f55aa6d038))
* **release:** 🐛 point the manifest back to the last tagged release ([#89](https://github.com/Sette/hmc-torch/issues/89)) ([9a44386](https://github.com/Sette/hmc-torch/commit/9a443864bfa9241b15d88394c8e42323ba3d82d9))


### Documentation

* **claude:** 📝 add dense R memory measurement script documentation ([0fc69c8](https://github.com/Sette/hmc-torch/commit/0fc69c84d1eb1bf5dd7b9dba55a3788e93b7ee58))
* **ijcnn:** 📝 anonymize the submission and align method text with the protocol ([a464174](https://github.com/Sette/hmc-torch/commit/a464174388c5e743f1a71ce213a17a6510ac1fa0))
* **ijcnn:** 📝 anonymize the submission and align method text with the protocol ([ae112ff](https://github.com/Sette/hmc-torch/commit/ae112ffeea483326e9b9dc4747d0b3c34a0e7531))
* **ijcnn:** 📝 apply review fixes to the IJCNN paper ([5cd367a](https://github.com/Sette/hmc-torch/commit/5cd367a0fe84678a9c986707cc10b84b2e2a6c09))
* **specs:** 📝 add general audit report and specs 19-25 ([acd019e](https://github.com/Sette/hmc-torch/commit/acd019e7c4ad44e4e0d1ebc9e516f30df79c8c77))
* **specs:** 📝 add general audit report and specs 19-25 ([181a32c](https://github.com/Sette/hmc-torch/commit/181a32ca592808b55e75ff4a673cd6784250cc96))
* **specs:** 📝 add IJCNN review report and specs 14-17 ([db57381](https://github.com/Sette/hmc-torch/commit/db573810eb50e59ba4f8182dfa0f056db400b402))
* **specs:** 📝 confirm Surj reported numbers against the paper ([526ab60](https://github.com/Sette/hmc-torch/commit/526ab605cd88b272710c47ab96faa8a20719c965))
* **specs:** 📝 confirm Surj reported numbers against the paper ([07d5ad2](https://github.com/Sette/hmc-torch/commit/07d5ad24bd3a2d627f52105fe520ad109800b257))
* **specs:** 📝 mark orphan figure cleanup as done in spec 21 ([707a241](https://github.com/Sette/hmc-torch/commit/707a2417d07e303d0d8d55cfe3020af0a433d6a7))
* **specs:** 📝 mark orphan figure cleanup as done in spec 21 ([c6619e6](https://github.com/Sette/hmc-torch/commit/c6619e67b8ef039beb0d9b6c7af586e136d23353))
* **specs:** 📝 point Surj provenance to the standalone surj-repro repository ([36da4af](https://github.com/Sette/hmc-torch/commit/36da4afbd0cc0c68b456d40776d8a3d1b6550c9f))
* **specs:** 📝 record execution of specs 19-25 ([588def2](https://github.com/Sette/hmc-torch/commit/588def283344116d31d3c3388e79b27df73ff5c0))
* **specs:** 📝 record execution of specs 19-25 ([ce73af6](https://github.com/Sette/hmc-torch/commit/ce73af630c0c3a01d2c4d4f8d754429657812eed))
* **specs:** 📝 record second verification pass of the audit ([dac791f](https://github.com/Sette/hmc-torch/commit/dac791f9e72e21e04b66be4b6a90c998fd9901b0))
* **specs:** 📝 record second verification pass of the audit ([1b08559](https://github.com/Sette/hmc-torch/commit/1b085591bbe1299dd67333fb31bfc729d41ae1af))

## [0.1.1](https://github.com/Sette/hmc-torch/compare/hmc-torch-v0.1.0...hmc-torch-v0.1.1) (2026-11-10)


### Documentation

* **skills:** 📝 put emoji after the conventional type ([8abe521](https://github.com/Sette/hmc-torch/commit/8abe5212ff7cc86efab31025a3d1d8d39eb459bb))

## [0.1.0](https://github.com/Sette/hmc-torch/compare/hmc-torch-v0.0.11...hmc-torch-v0.1.0) (2026-11-10)


### Features

* paper experiments — HPT, SR-GAE, autoencoders ([b12606a](https://github.com/Sette/hmc-torch/commit/b12606a37400e87e8ce5e71c5c96646c0a761157))

## [0.0.11](https://github.com/Sette/hmc-torch/compare/hmc-torch-v0.0.10...hmc-torch-v0.0.11) (2026-10-17)


### Miscellaneous Chores

* release 0.0.11 ([#56](https://github.com/Sette/hmc-torch/issues/56)) ([9b6c2ba](https://github.com/Sette/hmc-torch/commit/9b6c2ba9708141c4ba6236c6070924a0c8a58cda))
