package com.github.xandergos.terraindiffusionmc.world;

import com.github.xandergos.terraindiffusionmc.config.TerrainDiffusionConfig;
import com.github.xandergos.terraindiffusionmc.pipeline.LocalTerrainProvider;
import com.github.xandergos.terraindiffusionmc.pipeline.LocalTerrainProvider.HeightmapData;
import com.mojang.serialization.MapCodec;
import net.minecraft.util.dynamic.CodecHolder;
import net.minecraft.world.gen.densityfunction.DensityFunction;

public class TerrainDiffusionDensityFunction implements DensityFunction {
    public static final MapCodec<TerrainDiffusionDensityFunction> CODEC =
            MapCodec.unit(TerrainDiffusionDensityFunction::new);

    public static final CodecHolder<TerrainDiffusionDensityFunction> CODEC_HOLDER = CodecHolder.of(CODEC);

    /**
     * Region side length and its log2, resolved once. {@code tile_size} is fixed for the
     * JVM lifetime (config is read once at startup), so re-parsing it from the properties
     * map on every density sample is pure overhead.
     */
    private static final int TILE_SIZE = TerrainDiffusionConfig.tileSize();
    private static final int TILE_SHIFT = Integer.numberOfTrailingZeros(TILE_SIZE);

    @Override
    public double sample(DensityFunction.NoisePos pos) {
        return compute(pos);
    }

    public double compute(DensityFunction.NoisePos context) {
        int x = context.blockX();
        int z = context.blockZ();
        int y = context.blockY();

        int tileSize = TILE_SIZE;
        int tileShift = TILE_SHIFT;

        int tileX = x >> tileShift;
        int tileZ = z >> tileShift;

        int blockStartX = tileX << tileShift;
        int blockStartZ = tileZ << tileShift;
        int blockEndX = blockStartX + tileSize;
        int blockEndZ = blockStartZ + tileSize;

        HeightmapData data = LocalTerrainProvider.getInstance().fetchHeightmap(blockStartZ, blockStartX, blockEndZ, blockEndX);
        if (data == null || data.heightmap == null) {
            return -y;
        }

        int localX = Math.max(0, Math.min(data.width  - 1, x - blockStartX));
        int localZ = Math.max(0, Math.min(data.height - 1, z - blockStartZ));

        int targetHeight = HeightConverter.convertToMinecraftHeight(data.heightmap[localZ][localX]);
        return targetHeight - y;
    }

    private static final class FillContext {
        int blockStartX, blockStartZ, blockEndX, blockEndZ;
        HeightmapData data;

        void update(int x, int z) {
            if (x < blockStartX || x >= blockEndX) this.init(x, z);
            if (z < blockStartZ || z >= blockEndZ) this.init(x, z);
        }

        void init(int x, int z) {
            int tileSize = TILE_SIZE;
            int tileShift = TILE_SHIFT;

            int tileX = x >> tileShift;
            int tileZ = z >> tileShift;

            this.blockStartX = tileX << tileShift;
            this.blockStartZ = tileZ << tileShift;
            this.blockEndX = blockStartX + tileSize;
            this.blockEndZ = blockStartZ + tileSize;

            this.data = LocalTerrainProvider.getInstance()
                .fetchHeightmap(blockStartZ, blockStartX, blockEndZ, blockEndX);
        }
    }

    @Override
    public void fill(double[] densities, DensityFunction.EachApplier applier) {
        if (densities.length == 0) return;

        FillContext ctx = new FillContext();
        DensityFunction.NoisePos pos = applier.at(0);
        int lastX = pos.blockX();
        int lastZ = pos.blockZ();
        ctx.init(lastX, lastZ);

        boolean hasData = false;
        int targetHeight = 0;

        HeightmapData data = ctx.data;
        if (data != null && data.heightmap != null) {
            hasData = true;
            int localX = Math.max(0, Math.min(data.width  - 1, lastX - ctx.blockStartX));
            int localZ = Math.max(0, Math.min(data.height - 1, lastZ - ctx.blockStartZ));
            targetHeight = HeightConverter.convertToMinecraftHeight(data.heightmap[localZ][localX]);
        }

        for (int i = 0; i < densities.length; i++) {
            pos = applier.at(i);
            int x = pos.blockX();
            int z = pos.blockZ();
            int y = pos.blockY();

            if (x != lastX || z != lastZ) {
                lastX = x;
                lastZ = z;
                ctx.update(x, z);

                data = ctx.data;
                if (data != null && data.heightmap != null) {
                    hasData = true;
                    int localX = Math.max(0, Math.min(data.width  - 1, x - ctx.blockStartX));
                    int localZ = Math.max(0, Math.min(data.height - 1, z - ctx.blockStartZ));
                    targetHeight = HeightConverter.convertToMinecraftHeight(data.heightmap[localZ][localX]);
                } else {
                    hasData = false;
                }
            }

            if (!hasData) {
                densities[i] = -y;
            } else {
                densities[i] = targetHeight - y;
            }
        }
    }

    @Override
    public DensityFunction apply(DensityFunction.DensityFunctionVisitor visitor) {
        return visitor.apply(this);
    }

    @Override
    public double minValue() {
        return -64;
    }

    @Override
    public double maxValue() {
        return 1024;
    }

    @Override
    public CodecHolder<? extends DensityFunction> getCodecHolder() {
        return CODEC_HOLDER;
    }
}
