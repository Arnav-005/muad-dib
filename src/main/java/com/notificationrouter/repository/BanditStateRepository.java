package com.notificationrouter.repository;

import com.notificationrouter.entity.BanditState;
import com.notificationrouter.model.Action;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.stereotype.Repository;

import java.util.List;
import java.util.Optional;
import java.util.UUID;

@Repository
public interface BanditStateRepository extends JpaRepository<BanditState, UUID> {
    Optional<BanditState> findByUserIdAndArm(UUID userId, Action arm);
    List<BanditState> findByUserId(UUID userId);
}
