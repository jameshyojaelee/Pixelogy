import { z } from 'zod';

/**
 * Spatial omics schemas matching `crates/pixelogy-codecs/src/spatial_omics.rs`
 * (10x Visium CytAssist, AnnData `.h5ad`, SpatialData `.zarr`, and 10x Xenium).
 */

export const SpatialModalitySchema = z.enum([
  'visium_cyt_assist',
  'ann_data_h5ad',
  'spatial_data_zarr',
  'xenium',
]);
export type SpatialModality = z.infer<typeof SpatialModalitySchema>;

export const MatrixStorageKindSchema = z.enum(['csr', 'csc', 'dense']);
export type MatrixStorageKind = z.infer<typeof MatrixStorageKindSchema>;

export const SpatialExpressionMatrixSchema = z.object({
  name: z.string().min(1),
  n_obs: z.number().int().nonnegative(),
  n_vars: z.number().int().nonnegative(),
  storage: MatrixStorageKindSchema,
  is_raw_counts: z.boolean(),
  data: z.array(z.number().finite()),
  indices: z.array(z.number().int().nonnegative()),
  indptr: z.array(z.number().int().nonnegative()),
});
export type SpatialExpressionMatrix = z.infer<typeof SpatialExpressionMatrixSchema>;

export const SpatialSpotSchema = z.object({
  barcode: z.string().min(1),
  x: z.number().finite(),
  y: z.number().finite(),
  z: z.number().finite().nullable().optional(),
  in_tissue: z.boolean().nullable().optional(),
  array_row: z.number().int().nullable().optional(),
  array_col: z.number().int().nullable().optional(),
});
export type SpatialSpot = z.infer<typeof SpatialSpotSchema>;

export const SpatialScaleFactorsSchema = z.object({
  spot_diameter_fullres: z.number().finite().positive().nullable().optional(),
  tissue_hires_scalef: z.number().finite().positive().nullable().optional(),
  tissue_lowres_scalef: z.number().finite().positive().nullable().optional(),
  fiducial_diameter_fullres: z.number().finite().positive().nullable().optional(),
  regist_target_img_scalef: z.number().finite().positive().nullable().optional(),
});
export type SpatialScaleFactors = z.infer<typeof SpatialScaleFactorsSchema>;

export const SpatialPolygonSchema = z.object({
  id: z.string().min(1),
  centroid: z.tuple([z.number().finite(), z.number().finite()]),
  radius: z.number().finite().positive().nullable().optional(),
  vertices: z.array(z.tuple([z.number().finite(), z.number().finite()])),
});
export type SpatialPolygon = z.infer<typeof SpatialPolygonSchema>;

export const SpatialOmicsDatasetSchema = z.object({
  name: z.string().min(1),
  modality: SpatialModalitySchema,
  n_obs: z.number().int().nonnegative(),
  n_vars: z.number().int().nonnegative(),
  barcodes: z.array(z.string()),
  var_names: z.array(z.string()),
  var_ids: z.array(z.string()),
  spots: z.array(SpatialSpotSchema),
  scale_factors: SpatialScaleFactorsSchema.nullable().optional(),
  primary_matrix: SpatialExpressionMatrixSchema.nullable().optional(),
  raw_counts: SpatialExpressionMatrixSchema.nullable().optional(),
  layers: z.record(z.string(), SpatialExpressionMatrixSchema).default({}),
  obs_columns: z.record(z.string(), z.array(z.string())).default({}),
  polygons: z.array(SpatialPolygonSchema).default([]),
  metadata: z.record(z.string(), z.string()).default({}),
});
export type SpatialOmicsDataset = z.infer<typeof SpatialOmicsDatasetSchema>;

export const SpatialGeneVectorSchema = z.object({
  gene_name: z.string().min(1),
  gene_id: z.string().nullable().optional(),
  var_index: z.number().int().nonnegative(),
  layer_name: z.string().min(1),
  is_raw_counts: z.boolean(),
  barcodes: z.array(z.string()),
  x: z.array(z.number().finite()),
  y: z.array(z.number().finite()),
  values: z.array(z.number().finite()),
  min: z.number().finite(),
  max: z.number().finite(),
  mean: z.number().finite(),
  nonzero_count: z.number().int().nonnegative(),
});
export type SpatialGeneVector = z.infer<typeof SpatialGeneVectorSchema>;
