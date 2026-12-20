package edu.rutgers.sp2729.backend;

import jakarta.validation.constraints.DecimalMax;
import jakarta.validation.constraints.DecimalMin;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.NotNull;
import java.time.Instant;

/**
 * One detection sent by a camera. Field names match docs/event-format.md.
 * id and description are filled in by the backend.
 */
public record DetectionEvent(
        Long id,
        @NotBlank String deviceId,
        @NotNull Instant timestamp,
        @NotBlank String label,
        @NotNull @DecimalMin("0.0") @DecimalMax("1.0") Double confidence,
        @NotNull Boolean deterrentTriggered,
        String imageBase64,
        String description) {

    DetectionEvent withIdAndDescription(long newId, String newDescription) {
        return new DetectionEvent(newId, deviceId, timestamp, label, confidence,
                deterrentTriggered, imageBase64, newDescription);
    }
}
